"""Albumentations-style augmentation pipelines for underwater imagery.

The full augmentation suite (color jitter, motion blur, fog overlay, etc.) is
implemented via Albumentations when available. The helpers here provide
sensible defaults and a registry so that training scripts can pick a pipeline
by name.
"""

from __future__ import annotations

from typing import Callable, Dict

try:
    import albumentations as A  # type: ignore
except ImportError:  # pragma: no cover
    A = None  # type: ignore


def _require_albumentations() -> None:
    if A is None:
        raise RuntimeError(
            "albumentations is required for augmentation pipelines; "
            "install it with `pip install albumentations`."
        )


def _identity() -> Callable:
    _require_albumentations()
    return A.Compose([])


def _clahe_only() -> Callable:
    _require_albumentations()
    return A.Compose([A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0)])


def _full() -> Callable:
    _require_albumentations()
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(p=0.3),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        ]
    )


PIPELINES: Dict[str, Callable] = {
    "identity": _identity,
    "clahe": _clahe_only,
    "full": _full,
}


def get_pipeline(name: str) -> Callable:
    """Return a configured augmentation pipeline by name.

    Args:
        name: One of ``"identity"``, ``"clahe"``, ``"full"``.

    Raises:
        KeyError: If ``name`` is not registered.
    """
    if name not in PIPELINES:
        raise KeyError(
            f"Unknown pipeline '{name}'. Available: {sorted(PIPELINES)}"
        )
    return PIPELINES[name]()
