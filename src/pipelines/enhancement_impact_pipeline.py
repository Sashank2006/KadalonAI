"""Pipeline that reproduces the README's headline finding:
"Enhancement improves human perception but decreases YOLOv8 detection confidence."

Steps:
    1. Load a list of image paths.
    2. For each image, run the detector on the raw version and on the enhanced version.
    3. Compute per-image and average confidence change.
    4. Write a JSON report to outputs/results/enhancement_impact.json.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.pipelines.base import Pipeline, PipelineContext, Step
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ImageImpact:
    image: str
    raw_top_confidence: float
    enhanced_top_confidence: float
    delta: float
    raw_num_detections: int
    enhanced_num_detections: int


def _top_confidence(detections: List[Dict[str, Any]]) -> float:
    if not detections:
        return 0.0
    return float(max(d.get("confidence", 0.0) for d in detections))


class CollectImagesStep(Step):
    name = "collect_images"

    def __init__(self, image_dir: str, extensions: tuple = (".png", ".jpg", ".jpeg")) -> None:
        self.image_dir = Path(image_dir)
        self.extensions = extensions

    def run(self, context: PipelineContext) -> PipelineContext:
        if not self.image_dir.is_dir():
            context.record_error(f"image_dir not found: {self.image_dir}")
            return context
        paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in self.extensions
        )
        context.artifacts["image_paths"] = paths
        logger.info("Found %d images in %s", len(paths), self.image_dir)
        return context


class PairwiseDetectionStep(Step):
    name = "pairwise_detection"

    def __init__(
        self,
        model_path: str,
        enhancement_method: str = "clahe",
        confidence_threshold: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.enhancement_method = enhancement_method
        self.confidence_threshold = confidence_threshold
        self.device = device

    def run(self, context: PipelineContext) -> PipelineContext:
        from src.models.inference import Detector
        from src.enhancement.clahe import apply_clahe  # default; override via _apply()

        detector = Detector(
            model_path=self.model_path,
            device=self.device,
            confidence_threshold=self.confidence_threshold,
        )
        enhancers = {
            "clahe": lambda img: apply_clahe(img),
            "white_balance": __import__("src.enhancement.white_balance", fromlist=["apply_white_balance"]).apply_white_balance,
            "dark_channel_prior": __import__("src.enhancement.dark_channel_prior", fromlist=["apply_dark_channel_prior"]).apply_dark_channel_prior,
            "histogram_eq": __import__("src.enhancement.histogram_eq", fromlist=["apply_histogram_equalization"]).apply_histogram_equalization,
        }
        enhancer = enhancers[self.enhancement_method]

        impacts: List[Dict[str, Any]] = []
        from src.data.loader import load_image

        for path in context.artifacts.get("image_paths", []):
            try:
                img = load_image(path)
                enhanced = enhancer(img)
            except Exception as exc:
                context.record_error(f"Image prep failed for {path}: {exc}")
                continue

            try:
                raw_dets = detector.predict(img, confidence_threshold=self.confidence_threshold)
                enh_dets = detector.predict(enhanced, confidence_threshold=self.confidence_threshold)
            except NotImplementedError as exc:
                context.record_error(f"Detector not yet wired: {exc}")
                return context

            impact = ImageImpact(
                image=str(path),
                raw_top_confidence=_top_confidence(raw_dets),
                enhanced_top_confidence=_top_confidence(enh_dets),
                delta=_top_confidence(enh_dets) - _top_confidence(raw_dets),
                raw_num_detections=len(raw_dets),
                enhanced_num_detections=len(enh_dets),
            )
            impacts.append(asdict(impact))
            logger.info(
                "%s raw=%.3f enhanced=%.3f delta=%+.3f",
                path.name, impact.raw_top_confidence, impact.enhanced_top_confidence, impact.delta,
            )

        context.artifacts["impacts"] = impacts
        if impacts:
            deltas = [i["delta"] for i in impacts]
            context.metrics["enhancement_impact"] = {
                "method": self.enhancement_method,
                "num_images": len(impacts),
                "mean_delta": float(np.mean(deltas)),
                "median_delta": float(np.median(deltas)),
                "min_delta": float(np.min(deltas)),
                "max_delta": float(np.max(deltas)),
            }
        return context


class WriteReportStep(Step):
    name = "write_report"

    def __init__(self, output_path: str) -> None:
        self.output_path = Path(output_path)

    def run(self, context: PipelineContext) -> PipelineContext:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "impacts": context.artifacts.get("impacts", []),
            "summary": context.metrics.get("enhancement_impact", {}),
        }
        self.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Wrote report to %s", self.output_path)
        return context


class EnhancementImpactPipeline(Pipeline):
    name = "enhancement_impact"

    def __init__(
        self,
        image_dir: str,
        model_path: str,
        output_path: str = "outputs/results/enhancement_impact.json",
        enhancement_method: str = "clahe",
        device: str = "cpu",
        confidence_threshold: float = 0.5,
        output_dir: Optional[str] = None,
    ) -> None:
        super().__init__(output_dir=output_dir)
        self._image_dir = image_dir
        self._model_path = model_path
        self._output_path = output_path
        self._enhancement_method = enhancement_method
        self._device = device
        self._conf = confidence_threshold

    def steps(self) -> List[Step]:
        return [
            CollectImagesStep(self._image_dir),
            PairwiseDetectionStep(
                model_path=self._model_path,
                enhancement_method=self._enhancement_method,
                confidence_threshold=self._conf,
                device=self._device,
            ),
            WriteReportStep(self._output_path),
        ]


def run_enhancement_impact(
    image_dir: str = "images",
    model_path: str = "outputs/models/best.pt",
    output_path: str = "outputs/results/enhancement_impact.json",
    enhancement_method: str = "clahe",
    device: str = "cpu",
    confidence_threshold: float = 0.5,
) -> PipelineContext:
    return EnhancementImpactPipeline(
        image_dir=image_dir,
        model_path=model_path,
        output_path=output_path,
        enhancement_method=enhancement_method,
        device=device,
        confidence_threshold=confidence_threshold,
    ).run()
