"""CLI wrapper that runs the class-label unification from ``src.data.unify_classes``.

This is the migrated entry point (it used to live at
``notebooks/unify_classes.py``). All real work is in
``src.data.unify_classes.merge_class_labels``.

Usage:
    python scripts/unify_classes.py --annotations <labels_dir> --sources <dir1> ... --source-names naval mines brackish
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.unify_classes import (  # noqa: E402
    DEFAULT_LABEL_MAPPING,
    collect_stems,
    merge_class_labels,
)
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unify YOLO label class IDs across the combined underwater dataset."
    )
    parser.add_argument("--annotations", required=True, type=str,
                        help="Directory containing YOLO .txt label files.")
    parser.add_argument("--sources", nargs="+", required=True, type=str,
                        help="Image directories. Files here are used to "
                             "determine each label's source dataset.")
    parser.add_argument("--source-names", nargs="+", required=True, type=str,
                        help="Dataset names matching --sources (e.g. naval mines brackish).")
    parser.add_argument("--out", type=str, default=None,
                        help="Optional path to write a JSON summary of counts.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if len(args.sources) != len(args.source_names):
        logger.error("--sources and --source-names must be the same length")
        return 1

    source_files = {
        name: collect_stems(paths=[args.sources[i]])
        for i, name in enumerate(args.source_names)
    }

    logger.info("Unifying labels under %s with mapping %s", args.annotations, DEFAULT_LABEL_MAPPING)
    counts = merge_class_labels(args.annotations, source_files=source_files)
    logger.info("Counts: %s", counts)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(counts, indent=2), encoding="utf-8")
        logger.info("Wrote summary to %s", out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
