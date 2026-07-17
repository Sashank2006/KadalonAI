"""Model evaluation utilities (mAP, precision, recall, confusion matrix)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.config import load_config


class YOLOEvaluator:
    """Evaluate a trained YOLOv8 model on a held-out test set.

    Args:
        config_path: Path to a YAML eval config (see ``configs/training_config.yaml``).
        model_path: Optional override for the checkpoint to evaluate.
    """

    def __init__(
        self,
        config_path: str | Path,
        model_path: Optional[str | Path] = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = load_config(self.config_path)
        self.model_path = Path(
            model_path
            or self.config.get("evaluation", {}).get("model_path", "outputs/models/best.pt")
        )

    def evaluate(self, test_data: Optional[str | Path] = None) -> Dict[str, Any]:
        """Run the full evaluation pipeline.

        Args:
            test_data: Optional override for the test data root.

        Returns:
            Dict with keys ``mAP50``, ``precision``, ``recall``, ``per_class``, ``confusion_matrix``.

        Raises:
            NotImplementedError: Reserved for the full eval pipeline.
        """
        raise NotImplementedError(
            "YOLOEvaluator.evaluate() will load the model via ultralytics.YOLO and "
            "return a metrics dict. Stub left intentionally for clean imports."
        )
