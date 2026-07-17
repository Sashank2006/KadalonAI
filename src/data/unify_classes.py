"""Class-label unification for the combined underwater dataset.

The original KadalonAI pipeline merged three YOLO-format datasets (Naval,
Mines, Brackish) into a binary threat (1) / non-threat (0) labelling scheme.
This module exposes that logic as importable functions so the migration
script under ``scripts/unify_classes.py`` can call into it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping, Set, Tuple

# Default class-id mapping for the three source datasets used in the project.
DEFAULT_LABEL_MAPPING: Dict[str, int] = {
    "naval": 1,    # THREAT (Naval)
    "mines": 1,    # THREAT (Underwater Mines)
    "brackish": 0,  # NON-THREAT (Brackish underwater imagery)
}


def collect_stems(paths: Iterable[str | Path], extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg")) -> Set[str]:
    """Collect filename stems (no extension) from one or more image directories.

    Args:
        paths: One or more directory paths to scan.
        extensions: Filename suffixes to include.

    Returns:
        Set of file stems.
    """
    stems: Set[str] = set()
    for p in paths:
        directory = Path(p)
        if not directory.is_dir():
            continue
        for f in directory.iterdir():
            if f.suffix.lower() in extensions:
                stems.add(f.stem)
    return stems


def merge_class_labels(
    annotation_dir: str | Path,
    source_files: Mapping[str, Set[str]],
    mapping: Mapping[str, int] | None = None,
) -> Dict[str, int]:
    """Rewrite YOLO label files under ``annotation_dir`` to the unified scheme.

    Each ``.txt`` file's first column is replaced with the class id resolved
    by checking the file stem against ``source_files`` (dataset_name -> stems).

    Args:
        annotation_dir: Directory containing YOLO ``.txt`` label files.
        source_files: Mapping of dataset name -> set of file stems.
        mapping: Optional override of the default class-id mapping.

    Returns:
        Counts dict with keys ``processed``, ``threat``, ``non_threat``.
    """
    label_mapping: Dict[str, int] = dict(mapping or DEFAULT_LABEL_MAPPING)
    label_dir = Path(annotation_dir)
    if not label_dir.is_dir():
        raise NotADirectoryError(f"annotation_dir is not a directory: {label_dir}")

    counts = {"processed": 0, "threat": 0, "non_threat": 0}
    for label_file in label_dir.glob("*.txt"):
        stem = label_file.stem
        dataset_type = next(
            (name for name, stems in source_files.items() if stem in stems),
            None,
        )
        if dataset_type is None:
            continue

        new_class = label_mapping.get(dataset_type)
        if new_class is None:
            continue

        with label_file.open("r", encoding="utf-8") as fh:
            lines = fh.readlines()

        rewritten: list[str] = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                parts[0] = str(new_class)
                rewritten.append(" ".join(parts) + "\n")

        with label_file.open("w", encoding="utf-8") as fh:
            fh.writelines(rewritten)

        counts["processed"] += 1
        if new_class == 1:
            counts["threat"] += 1
        else:
            counts["non_threat"] += 1

    return counts
