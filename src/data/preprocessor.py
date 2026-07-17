"""Image preprocessing utilities (resize, normalize, split)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


def resize(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize an image to ``(width, height)`` using bilinear interpolation.

    Args:
        image: Input image as a numpy array.
        target_size: ``(width, height)`` tuple.

    Returns:
        Resized image.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python is required for resize")
    if len(target_size) != 2:
        raise ValueError("target_size must be a (width, height) tuple")
    return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)


def normalize(
    image: np.ndarray,
    mean: Sequence[float] = (0.0, 0.0, 0.0),
    std: Sequence[float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Per-channel standardize an image: ``(x - mean) / std``.

    Args:
        image: Input image as a numpy array, dtype uint8 or float.
        mean: Per-channel mean.
        std: Per-channel standard deviation.

    Returns:
        Float32 array of the same shape as ``image``.
    """
    if image.ndim != 3 or image.shape[2] != len(mean) or image.shape[2] != len(std):
        raise ValueError(
            f"image channels ({image.shape[2] if image.ndim == 3 else '?'}) "
            f"must match len(mean) and len(std)"
        )
    img = image.astype(np.float32)
    if img.max() > 1.5:  # treat as 0-255
        img /= 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
    return (img - mean_arr) / std_arr


def split_train_val_test(
    items: Sequence[Path | str],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Tuple[list, list, list]:
    """Deterministic train/val/test split.

    Args:
        items: Items to split (paths or strings).
        ratios: Fractions that sum to 1.0.
        seed: RNG seed for reproducibility.

    Returns:
        ``(train, val, test)`` lists.

    Raises:
        NotImplementedError: Reserved for full implementation with stratification.
    """
    raise NotImplementedError(
        "split_train_val_test: full stratified splitter is a planned follow-up; "
        "use sklearn.model_selection.train_test_split twice for now."
    )
