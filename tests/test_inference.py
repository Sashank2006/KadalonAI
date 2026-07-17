"""Tests for the inference engine."""

from __future__ import annotations

import importlib

import numpy as np
import pytest


def test_detector_path_raises_until_implemented(tmp_path) -> None:
    """Detector.predict_path should propagate NotImplementedError until predict() is wired."""
    mod = importlib.import_module("src.models.inference")
    detector = mod.Detector(model_path="outputs/models/best.pt", device="cpu", confidence_threshold=0.5)

    fake = tmp_path / "fake.png"
    fake.write_bytes(b"\x89PNG\r\n\x1a\nnot-a-real-png")
    with pytest.raises((NotImplementedError, RuntimeError, FileNotFoundError)):
        detector.predict_path(str(fake))


def test_detector_predict_with_array() -> None:
    mod = importlib.import_module("src.models.inference")
    detector = mod.Detector(model_path="outputs/models/best.pt", device="cpu")
    with pytest.raises(NotImplementedError):
        detector.predict(np.zeros((64, 64, 3), dtype=np.uint8))
