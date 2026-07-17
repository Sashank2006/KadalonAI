"""Image and dataset loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import cv2  # type: ignore
except ImportError as e:  # pragma: no cover
    cv2 = None
    _CV2_IMPORT_ERROR = e
else:
    _CV2_IMPORT_ERROR = None


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as a BGR uint8 numpy array.

    Args:
        path: Path to an image file readable by OpenCV.

    Returns:
        Image as ``np.ndarray`` of shape ``(H, W, 3)`` in BGR order.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: If OpenCV cannot decode the file or is not installed.
    """
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is required for load_image but is not installed"
        ) from _CV2_IMPORT_ERROR

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")

    image = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"OpenCV failed to decode image: {p}")
    return image


def load_dataset(
    directory: str | Path,
    extensions: Iterable[str] = (".jpg", ".jpeg", ".png", ".bmp"),
) -> list[str]:
    """Recursively collect image file paths under ``directory``.

    Args:
        directory: Root directory to scan.
        extensions: Filename suffixes (lowercase, with leading dot) to include.

    Returns:
        Sorted list of absolute path strings.
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    return sorted(
        str(p.resolve()) for p in root.rglob("*") if p.suffix.lower() in exts
    )
