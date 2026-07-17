"""YOLOv8 model trainer.

The full training loop is intentionally left as a future extension; this
module provides the wiring (config loading, checkpoint paths, ultralytics
import) so that ``scripts/train.py`` can call into a stable interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.config import load_config


class YOLOTrainer:
    """Trainer for a YOLOv8 model on the underwater dataset.

    Args:
        config_path: Path to a YAML training config (see ``configs/training_config.yaml``).
        model_variant: One of ``yolov8n``, ``yolov8s``, ``yolov8m``, ``yolov8l``, ``yolov8x``.
            Defaults to the value in the config or ``"yolov8s"``.
    """

    DEFAULT_VARIANT = "yolov8s"

    def __init__(
        self,
        config_path: str | Path,
        model_variant: Optional[str] = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = load_config(self.config_path)
        self.model_variant = model_variant or self.config.get("model", {}).get(
            "variant", self.DEFAULT_VARIANT
        )
        self.model: Any = None  # populated in train()
        self.checkpoint_dir = Path(
            self.config.get("training", {}).get("checkpoint_dir", "outputs/models")
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train(self) -> Dict[str, Any]:
        """Run the training loop.

        Returns:
            A results dict with at least ``best_map50`` and ``final_epoch`` keys.

        Raises:
            NotImplementedError: Reserved for the full training-loop extension.
        """
        raise NotImplementedError(
            "YOLOTrainer.train() is a planned extension. "
            "Wire ultralytics.YOLO(model_variant).train(...) here."
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist the current model state to ``path``."""
        raise NotImplementedError(
            "save_checkpoint depends on YOLOTrainer.train() being implemented."
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore model state from ``path``."""
        raise NotImplementedError(
            "load_checkpoint depends on YOLOTrainer.train() being implemented."
        )
