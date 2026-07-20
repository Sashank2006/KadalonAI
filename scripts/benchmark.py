"""Benchmark inference latency for a YOLOv8 model on a small batch.

Usage:
    python scripts/benchmark.py --model outputs/models/best.pt --imgsz 640 --runs 50
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8 inference latency.")
    parser.add_argument("--model", type=str, required=True, help="Path to a YOLOv8 .pt checkpoint.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (square).")
    parser.add_argument("--runs", type=int, default=50, help="Number of warmup + timed runs.")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warmup runs to discard.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.is_file():
        logger.error("Model not found: %s", model_path)
        return 1

    try:
        import numpy as np
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:  # pragma: no cover
        logger.error("ultralytics + numpy are required: %s", e)
        return 1

    logger.info("Loading model %s", model_path)
    model = YOLO(str(model_path))

    # Synthetic image of the target size, BGR uint8.
    img = np.random.randint(0, 256, (args.imgsz, args.imgsz, 3), dtype=np.uint8)

    # Warmup
    for _ in range(args.warmup):
        model.predict(img, verbose=False)

    times_ms: list[float] = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        model.predict(img, verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    p50 = times_ms[len(times_ms) // 2]
    p95 = times_ms[int(len(times_ms) * 0.95)]
    p99 = times_ms[int(len(times_ms) * 0.99)]
    mean = statistics.mean(times_ms)
    stdev = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    fps = 1000.0 / mean

    logger.info(
        "Benchmark: runs=%d imgsz=%d mean=%.2fms stdev=%.2fms p50=%.2fms p95=%.2fms p99=%.2fms FPS=%.1f",
        args.runs, args.imgsz, mean, stdev, p50, p95, p99, fps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
