"""Run inference on a single image with a trained YOLOv8 model.

Usage:
    python scripts/infer.py --image images/1.png
    python scripts/infer.py --image images/1.png --model outputs/models/best.pt --conf 0.25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.inference import Detector  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on a single image.")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--model", type=str, default="outputs/models/best.pt",
                        help="Path to the model checkpoint.")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda.")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Confidence threshold (0-1).")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional path to write the detection JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    detector = Detector(
        model_path=args.model,
        device=args.device,
        confidence_threshold=args.conf,
    )

    try:
        detections = detector.predict_path(args.image)
    except NotImplementedError as exc:
        logger.error("Inference pipeline not implemented yet: %s", exc)
        return 1

    logger.info("Detections: %s", detections)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(detections, indent=2), encoding="utf-8")
        logger.info("Wrote detections to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
