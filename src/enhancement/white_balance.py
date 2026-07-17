"""Gray-World white balance correction.

Assumes the average scene color under a neutral illuminant is gray, and
scales each channel to make the channel means equal.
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


def apply_white_balance(image: np.ndarray) -> np.ndarray:
    """Apply Gray-World white balance to a BGR uint8 image.

    Args:
        image: Input BGR uint8 image of shape ``(H, W, 3)``.

    Returns:
        White-balanced uint8 image of the same shape.
    """
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is required for apply_white_balance"
        ) from _CV2_IMPORT_ERROR
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected BGR image of shape (H, W, 3); got {image.shape}")

    img = image.astype(np.float32)
    avg_b, avg_g, avg_r = (img[..., i].mean() for i in range(3))
    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    # Avoid divide-by-zero on degenerate inputs.
    scale_b = avg_gray / max(avg_b, 1e-6)
    scale_g = avg_gray / max(avg_g, 1e-6)
    scale_r = avg_gray / max(avg_r, 1e-6)
    img[..., 0] *= scale_b
    img[..., 1] *= scale_g
    img[..., 2] *= scale_r

    return np.clip(img, 0, 255).astype(np.uint8)
