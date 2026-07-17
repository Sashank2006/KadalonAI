"""YOLOv8 inference engine.

Loads a trained checkpoint and runs detection on images or batches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.data.loader import load_image


class Detector:
    """Run YOLOv8 inference on a single image, a path, or a numpy array.

    Args:
        model_path: Path to a ``.pt`` checkpoint (e.g. ``outputs/models/best.pt``).
        device: ``"cpu"`` or ``"cuda"``.
        confidence_threshold: Minimum detection confidence to retain.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cpu",
        confidence_threshold: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.model: Any = None  # populated lazily in predict()

    def _load_model(self) -> Any:
        if self.model is None:
            try:
                from ultralytics import YOLO  # type: ignore
            except ImportError as e:  # pragma: no cover
                raise RuntimeError(
                    "ultralytics is required for inference. "
                    "Install with `pip install ultralytics`."
                ) from e
            self.model = YOLO(str(self.model_path))
        return self.model

    def predict(
        self,
        image: Union[str, Path, np.ndarray],
        confidence_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Run detection on a single image.

        Args:
            image: A file path or a numpy BGR image.
            confidence_threshold: Override the default threshold for this call.

        Returns:
            A list of detection dicts ``{class_id, class_name, confidence, bbox}``.

        Raises:
            NotImplementedError: Reserved for the real ultralytics call.
        """
        raise NotImplementedError(
            "Detector.predict() will use self._load_model()(image, conf=...). "
            "Stub left intentionally so the package imports cleanly."
        )

    def predict_path(self, image_path: str | Path) -> List[Dict[str, Any]]:
        """Convenience: load an image from disk then predict."""
        img = load_image(image_path)
        return self.predict(img)
