"""End-to-end inference pipeline with optional enhancement.

Composes a single image path through (optionally) an enhancement step and
then the YOLOv8 detector, returning a structured result.

Steps:
    1. Load and validate the image.
    2. Apply the configured enhancement (clahe / white_balance / dark_channel_prior / histogram_eq).
    3. Run the detector on the (optionally enhanced) image.
    4. Return a structured result with timing.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.pipelines.base import Pipeline, PipelineContext, Step
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LoadImageStep(Step):
    name = "load_image"

    def __init__(self, image: Union[str, Path, np.ndarray]) -> None:
        self._image = image

    def run(self, context: PipelineContext) -> PipelineContext:
        if isinstance(self._image, np.ndarray):
            context.artifacts["image_raw"] = self._image
        else:
            from src.data.loader import load_image
            context.artifacts["image_raw"] = load_image(self._image)
            context.artifacts["image_path"] = str(self._image)
        return context


class EnhanceImageStep(Step):
    name = "enhance_image"

    def __init__(self, method: str = "clahe", **kwargs: Any) -> None:
        if method not in {"clahe", "white_balance", "dark_channel_prior", "histogram_eq"}:
            raise ValueError(f"Unknown enhancement method: {method}")
        self.method = method
        self.kwargs = kwargs

    def _apply(self, image: np.ndarray) -> np.ndarray:
        if self.method == "clahe":
            from src.enhancement.clahe import apply_clahe
            return apply_clahe(image, **self.kwargs)
        if self.method == "white_balance":
            from src.enhancement.white_balance import apply_white_balance
            return apply_white_balance(image, **self.kwargs)
        if self.method == "dark_channel_prior":
            from src.enhancement.dark_channel_prior import apply_dark_channel_prior
            return apply_dark_channel_prior(image, **self.kwargs)
        if self.method == "histogram_eq":
            from src.enhancement.histogram_eq import apply_histogram_equalization
            return apply_histogram_equalization(image, **self.kwargs)
        raise AssertionError("unreachable")

    def run(self, context: PipelineContext) -> PipelineContext:
        raw = context.artifacts["image_raw"]
        t0 = time.perf_counter()
        try:
            context.artifacts["image_enhanced"] = self._apply(raw)
        except Exception as exc:
            context.record_error(f"Enhancement failed: {exc}")
            context.artifacts["image_enhanced"] = raw
        context.metrics.setdefault("enhancement_ms", {})[self.method] = (time.perf_counter() - t0) * 1000.0
        return context


class DetectStep(Step):
    name = "detect"

    def __init__(self, model_path: str, device: str = "cpu", confidence_threshold: float = 0.5) -> None:
        self.model_path = model_path
        self.device = device
        self.confidence_threshold = confidence_threshold

    def run(self, context: PipelineContext) -> PipelineContext:
        from src.models.inference import Detector

        detector = Detector(
            model_path=self.model_path,
            device=self.device,
            confidence_threshold=self.confidence_threshold,
        )
        image = context.artifacts.get("image_enhanced") or context.artifacts.get("image_raw")
        t0 = time.perf_counter()
        try:
            detections = detector.predict(image, confidence_threshold=self.confidence_threshold)
        except NotImplementedError as exc:
            context.record_error(f"Detector.predict() is not yet implemented: {exc}")
            detections = []
        context.metrics["inference_ms"] = (time.perf_counter() - t0) * 1000.0
        context.artifacts["detections"] = detections
        return context


class InferencePipeline(Pipeline):
    """Single-image inference pipeline with optional enhancement."""

    name = "inference"

    def __init__(
        self,
        image: Union[str, Path, np.ndarray],
        model_path: str,
        enhancement_method: Optional[str] = None,
        device: str = "cpu",
        confidence_threshold: float = 0.5,
        output_dir: Optional[str] = None,
    ) -> None:
        super().__init__(output_dir=output_dir)
        self._image = image
        self._model_path = model_path
        self._enhancement_method = enhancement_method
        self._device = device
        self._conf = confidence_threshold

    def steps(self) -> List[Step]:
        s: List[Step] = [LoadImageStep(self._image)]
        if self._enhancement_method is not None:
            s.append(EnhanceImageStep(method=self._enhancement_method))
        s.append(DetectStep(model_path=self._model_path, device=self._device, confidence_threshold=self._conf))
        return s


def run_inference(
    image: Union[str, Path, np.ndarray],
    model_path: str = "outputs/models/best.pt",
    enhancement_method: Optional[str] = None,
    device: str = "cpu",
    confidence_threshold: float = 0.5,
) -> PipelineContext:
    """Convenience wrapper used by scripts/infer.py."""
    pipeline = InferencePipeline(
        image=image,
        model_path=model_path,
        enhancement_method=enhancement_method,
        device=device,
        confidence_threshold=confidence_threshold,
    )
    return pipeline.run()
