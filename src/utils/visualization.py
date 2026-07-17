"""Visualization helpers: bounding boxes, side-by-side comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import matplotlib.pyplot as plt  # type: ignore
    import matplotlib.image as mpimg  # type: ignore
except ImportError:  # pragma: no cover
    plt = None  # type: ignore
    mpimg = None  # type: ignore


def plot_bounding_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: Sequence[str] | None = None,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes (xyxy) on a BGR image.

    Args:
        image: BGR uint8 image.
        boxes: ``(N, 4)`` array of ``(x1, y1, x2, y2)`` integer coordinates.
        labels: Optional list of length N with text to draw above each box.
        color: BGR color tuple.
        thickness: Line thickness in pixels.

    Returns:
        A new BGR uint8 image with boxes drawn.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python is required for plot_bounding_boxes")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected BGR image; got shape {image.shape}")

    out = image.copy()
    boxes = np.asarray(boxes, dtype=np.int32)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"boxes must be (N, 4); got {boxes.shape}")

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        if labels is not None and i < len(labels) and labels[i]:
            cv2.putText(
                out,
                str(labels[i]),
                (int(x1), max(int(y1) - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return out


def save_comparison(
    images: Iterable[np.ndarray],
    titles: Sequence[str],
    output_path: str | Path,
    figsize: Tuple[float, float] = (15, 5),
) -> Path:
    """Save a side-by-side comparison of images to a PNG file.

    Args:
        images: Iterable of BGR uint8 images of the same height.
        titles: One title per image.
        output_path: Destination ``.png`` path.
        figsize: Matplotlib figure size in inches.

    Returns:
        The output path as a ``Path``.
    """
    if plt is None or mpimg is None:
        raise RuntimeError(
            "matplotlib is required for save_comparison. "
            "Install with `pip install matplotlib`."
        )

    images = list(images)
    if len(images) != len(titles):
        raise ValueError(
            f"len(images)={len(images)} must equal len(titles)={len(titles)}"
        )

    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, img, title in zip(axes, images, titles):
        # Convert BGR -> RGB for matplotlib.
        if img.ndim == 3 and img.shape[2] == 3:
            rgb = img[..., ::-1]
        else:
            rgb = img
        ax.imshow(rgb)
        ax.set_title(title)
        ax.axis("off")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
