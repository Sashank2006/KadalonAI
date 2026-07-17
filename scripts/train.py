"""Train a YOLOv8 model on the underwater dataset.

Usage:
    python scripts/train.py --config configs/training_config.yaml
    python scripts/train.py --config configs/training_config.yaml --variant yolov8m
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/train.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.yolo_trainer import YOLOTrainer  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 underwater threat detector.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to the training config YAML.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Override the YOLOv8 variant (yolov8n/s/m/l/x).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger.info("Starting training with config=%s variant=%s", args.config, args.variant or "<from config>")

    trainer = YOLOTrainer(config_path=args.config, model_variant=args.variant)
    logger.info("Trainer initialized. variant=%s, checkpoint_dir=%s",
                trainer.model_variant, trainer.checkpoint_dir)

    try:
        results = trainer.train()
    except NotImplementedError as exc:
        logger.error("Training pipeline not implemented yet: %s", exc)
        return 1

    logger.info("Training complete. metrics=%s", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
