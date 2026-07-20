"""Launcher for the FastAPI inference server.

Equivalent to:
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000

Usage:
    python scripts/serve.py
    python scripts/serve.py --host 127.0.0.1 --port 8080 --reload
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the KadalonAI FastAPI inference server.")
    parser.add_argument("--host", default=os.environ.get("API_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("API_PORT", "8000")))
    parser.add_argument("--reload", action="store_true",
                        help="Enable auto-reload (development only).")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of uvicorn workers (set > 1 only with a real WSGI/ASGI runner).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover
        print(
            "uvicorn is not installed. Install with `pip install uvicorn[standard]` "
            "or `pip install kadalonai[serving]`.",
            file=sys.stderr,
        )
        raise SystemExit(1) from e

    uvicorn.run(
        "src.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
