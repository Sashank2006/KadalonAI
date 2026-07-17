"""Contrast Limited Adaptive Histogram Equalization (CLAHE).

Reference: Zuiderveld, "Contrast Limited Adaptive Histogram Equalization",
Graphics Gems IV, 1994.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2  # type: ignore
except ImportError as e:  # pragma: no cover
    cv2 = None
    _CV2_IMPORT_ERROR = e
else:
    _CV2_IMPORT_ERROR = None


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to an image.

    Operates on the L channel of LAB (preserves color), or directly on
    grayscale input.

    Args:
        image: Input BGR (or grayscale) uint8 image.
        clip_limit: Contrast limit threshold.
        tile_grid_size: ``(width, height)`` of the contextual regions.

    Returns:
        Enhanced uint8 image of the same shape as input.

    Raises:
        RuntimeError: If OpenCV is not installed.
    """
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is required for apply_clahe"
        ) from _CV2_IMPORT_ERROR

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )

    if image.ndim == 2:
        return clahe.apply(image)

    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    raise ValueError(f"Unsupported image shape: {image.shape}")
