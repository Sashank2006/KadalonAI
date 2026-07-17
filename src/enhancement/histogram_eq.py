"""Global histogram equalization (baseline contrast stretching)."""

from __future__ import annotations

import numpy as np

try:
    import cv2  # type: ignore
except ImportError as e:  # pragma: no cover
    cv2 = None
    _CV2_IMPORT_ERROR = e
else:
    _CV2_IMPORT_ERROR = None


def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization.

    - For grayscale input, equalizes the single channel directly.
    - For BGR input, equalizes the L channel in LAB color space to preserve hue.

    Args:
        image: Input uint8 image of shape ``(H, W)`` or ``(H, W, 3)``.

    Returns:
        Equalized uint8 image of the same shape as input.
    """
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is required for apply_histogram_equalization"
        ) from _CV2_IMPORT_ERROR

    if image.ndim == 2:
        return cv2.equalizeHist(image)

    if image.ndim == 3 and image.shape[2] == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    raise ValueError(f"Unsupported image shape: {image.shape}")
