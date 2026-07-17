"""Evaluate a trained YOLOv8 model on the test set.

Usage:
    python scripts/evaluate.py --config configs/training_config.yaml
    python scripts/evaluate.py --model outputs/models/best.pt --data datasets/processed/combined_dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.evaluation import YOLOEvaluator  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 model.")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml",
                        help="Path to the training config YAML.")
    parser.add_argument("--model", type=str, default=None,
                        help="Override the model checkpoint path.")
    parser.add_argument("--data", type=str, default=None,
                        help="Override the test data root path.")
    parser.add_argument("--output", type=str, default="outputs/results/metrics.json",
                        help="Where to write the metrics JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evaluator = YOLOEvaluator(config_path=args.config, model_path=args.model)
    logger.info("Evaluator ready. model=%s, test_data=%s",
                evaluator.model_path, args.data or "<from config>")

    try:
        metrics = evaluator.evaluate(test_data=args.data)
    except NotImplementedError as exc:
        logger.error("Evaluation pipeline not implemented yet: %s", exc)
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Wrote metrics to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
