"""Dark Channel Prior haze removal.

Reference: He, Sun, Tang, "Single Image Haze Removal Using Dark Channel Prior",
CVPR 2009. The implementation here targets underwater scenes where light
attenuation is wavelength-dependent (a common simplification).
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


def _dark_channel(image: np.ndarray, window_size: int) -> np.ndarray:
    """Compute the per-pixel dark channel: min over a window of min across channels."""
    if cv2 is None:
        raise RuntimeError("opencv-python is required") from _CV2_IMPORT_ERROR
    b, g, r = cv2.split(image)
    min_channel = cv2.min(cv2.min(b, g), r)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (window_size, window_size)
    )
    return cv2.erode(min_channel, kernel)


def _estimate_atmospheric_light(image: np.ndarray, dark: np.ndarray, top_percent: float = 0.001) -> np.ndarray:
    """Pick the atmospheric light as the mean of the brightest ``top_percent`` pixels in the dark channel."""
    flat = dark.flatten()
    n = max(1, int(flat.size * top_percent))
    indices = np.argpartition(flat, -n)[-n:]
    brightest = flat[indices]
    threshold = brightest.min()
    mask = dark > threshold
    return image[mask].mean(axis=0)


def apply_dark_channel_prior(
    image: np.ndarray,
    window_size: int = 15,
    omega: float = 0.95,
    transmission_floor: float = 0.1,
) -> np.ndarray:
    """Apply Dark Channel Prior dehazing to a BGR uint8 image.

    Args:
        image: Input BGR uint8 image.
        window_size: Patch size for the dark channel.
        omega: Haze retention factor (higher = more aggressive dehazing).
        transmission_floor: Lower bound on the transmission map to avoid division by zero.

    Returns:
        Dehazed BGR uint8 image.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python is required") from _CV2_IMPORT_ERROR
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected BGR image of shape (H, W, 3); got {image.shape}")

    img = image.astype(np.float32) / 255.0
    dark = _dark_channel(image, window_size)
    A = _estimate_atmospheric_light(img, dark).astype(np.float32)

    # Normalized image / A, then dark channel of that.
    norm = np.empty_like(img)
    for i in range(3):
        norm[..., i] = img[..., i] / max(A[i], 1e-6)
    dark_norm = _dark_channel((norm * 255).astype(np.uint8), window_size).astype(np.float32) / 255.0

    transmission = 1.0 - omega * dark_norm
    transmission = np.clip(transmission, transmission_floor, 1.0)

    result = np.empty_like(img)
    for i in range(3):
        result[..., i] = (img[..., i] - A[i]) / transmission + A[i]
    return np.clip(result * 255.0, 0, 255).astype(np.uint8)
