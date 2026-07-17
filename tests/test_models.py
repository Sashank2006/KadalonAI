"""Smoke tests for the models package: import, instantiability, NotImplementedError contract."""

from __future__ import annotations

import importlib

import pytest


def test_yolo_trainer_instantiation() -> None:
    mod = importlib.import_module("src.models.yolo_trainer")
    trainer = mod.YOLOTrainer(config_path="configs/training_config.yaml", model_variant="yolov8s")
    assert trainer.model_variant == "yolov8s"
    assert trainer.config_path.name == "training_config.yaml"


def test_yolo_trainer_train_not_implemented() -> None:
    mod = importlib.import_module("src.models.yolo_trainer")
    trainer = mod.YOLOTrainer(config_path="configs/training_config.yaml", model_variant="yolov8s")
    with pytest.raises(NotImplementedError):
        trainer.train()


def test_yolo_evaluator_instantiation() -> None:
    mod = importlib.import_module("src.models.evaluation")
    evaluator = mod.YOLOEvaluator(config_path="configs/training_config.yaml")
    assert evaluator.config_path.name == "training_config.yaml"
    with pytest.raises(NotImplementedError):
        evaluator.evaluate()


def test_detector_instantiation() -> None:
    mod = importlib.import_module("src.models.inference")
    detector = mod.Detector(model_path="outputs/models/best.pt", device="cpu", confidence_threshold=0.5)
    assert detector.confidence_threshold == 0.5
    with pytest.raises(NotImplementedError):
        detector.predict(np_zeros := __import__("numpy").zeros((32, 32, 3), dtype="uint8"))


def test_utils_config_loads_real_yaml() -> None:
    mod = importlib.import_module("src.utils.config")
    cfg = mod.load_config("configs/training_config.yaml")
    assert "training" in cfg
    assert cfg["enhancement"]["default_method"] in {"clahe", "white_balance", "dark_channel_prior", "histogram_eq"}
