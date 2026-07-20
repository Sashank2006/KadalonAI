"""Export a trained YOLOv8 checkpoint to ONNX for portable deployment.

Usage:
    python scripts/export_onnx.py --model outputs/models/best.pt --output outputs/models/best.onnx
    python scripts/export_onnx.py --model outputs/models/best.pt --imgsz 640 --half
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a YOLOv8 checkpoint to ONNX.")
    parser.add_argument("--model", type=str, required=True, help="Path to a YOLOv8 .pt checkpoint.")
    parser.add_argument("--output", type=str, default=None,
                        help="Output ONNX path. Defaults to <model>.onnx.")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size (square).")
    parser.add_argument("--half", action="store_true",
                        help="Export in FP16 (CUDA only).")
    parser.add_argument("--simplify", action="store_true",
                        help="Run onnx-simplifier on the exported graph.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.is_file():
        logger.error("Model not found: %s", model_path)
        return 1

    output = Path(args.output) if args.output else model_path.with_suffix(".onnx")
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:  # pragma: no cover
        logger.error("ultralytics is required: %s", e)
        return 1

    logger.info("Loading checkpoint %s", model_path)
    model = YOLO(str(model_path))
    logger.info("Exporting to ONNX at %s (imgsz=%d, half=%s)", output, args.imgsz, args.half)

    try:
        model.export(format="onnx", imgsz=args.imgsz, half=args.half, simplify=args.simplify)
    except Exception as exc:  # pragma: no cover
        logger.error("ONNX export failed: %s", exc)
        return 1

    logger.info("ONNX export complete: %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
