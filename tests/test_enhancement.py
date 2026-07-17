"""Tests for the image-enhancement modules.

These tests run only when OpenCV is installed. They verify that the
enhancement functions preserve image shape and produce a valid uint8 array.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def sample_bgr() -> np.ndarray:
    """A small synthetic BGR image with gradient intensity."""
    h, w = 32, 48
    g = np.linspace(0, 255, w, dtype=np.uint8)
    return np.tile(g, (h, 1)).reshape(h, w, 1).repeat(3, axis=2).copy()


def test_apply_clahe_preserves_shape(sample_bgr: np.ndarray) -> None:
    mod = importlib.import_module("src.enhancement.clahe")
    out = mod.apply_clahe(sample_bgr, clip_limit=2.0, tile_grid_size=(8, 8))
    assert out.shape == sample_bgr.shape
    assert out.dtype == np.uint8


def test_apply_histogram_equalization_preserves_shape(sample_bgr: np.ndarray) -> None:
    mod = importlib.import_module("src.enhancement.histogram_eq")
    out = mod.apply_histogram_equalization(sample_bgr)
    assert out.shape == sample_bgr.shape
    assert out.dtype == np.uint8


def test_apply_white_balance_preserves_shape(sample_bgr: np.ndarray) -> None:
    mod = importlib.import_module("src.enhancement.white_balance")
    out = mod.apply_white_balance(sample_bgr)
    assert out.shape == sample_bgr.shape
    assert out.dtype == np.uint8


def test_apply_dark_channel_prior_preserves_shape(sample_bgr: np.ndarray) -> None:
    mod = importlib.import_module("src.enhancement.dark_channel_prior")
    out = mod.apply_dark_channel_prior(sample_bgr, window_size=5)
    assert out.shape == sample_bgr.shape
    assert out.dtype == np.uint8
