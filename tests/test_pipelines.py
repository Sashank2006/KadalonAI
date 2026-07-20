"""Smoke tests for the pipelines package.

The goal here is just to confirm the wiring: each pipeline's ``steps()``
returns the expected ordered list, the base Pipeline.run() method handles
errors gracefully, and the inference pipeline correctly chains image load
+ enhancement + detect.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest


def test_base_pipeline_handles_step_errors(monkeypatch) -> None:
    from src.pipelines.base import Pipeline, PipelineContext, Step

    class Ok(Step):
        name = "ok"

        def run(self, context):
            context.metrics["ok"] = True
            return context

    class Bad(Step):
        name = "bad"

        def run(self, context):
            raise RuntimeError("boom")

    class P(Pipeline):
        name = "p"

        def steps(self):
            return [Ok(), Bad()]

    ctx = P(output_dir=None).run()
    assert ctx.metrics.get("ok") is True
    assert any("boom" in e for e in ctx.errors)


def test_inference_pipeline_steps() -> None:
    from src.pipelines.inference_pipeline import InferencePipeline

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    p = InferencePipeline(image=img, model_path="x.pt", enhancement_method="clahe", output_dir=None)
    names = [s.name for s in p.steps()]
    assert names == ["load_image", "enhance_image", "detect"]


def test_inference_pipeline_without_enhancement() -> None:
    from src.pipelines.inference_pipeline import InferencePipeline

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    p = InferencePipeline(image=img, model_path="x.pt", enhancement_method=None, output_dir=None)
    names = [s.name for s in p.steps()]
    assert names == ["load_image", "detect"]


def test_enhancement_impact_pipeline_steps() -> None:
    from src.pipelines.enhancement_impact_pipeline import EnhancementImpactPipeline

    p = EnhancementImpactPipeline(image_dir="images", model_path="x.pt", output_dir=None)
    names = [s.name for s in p.steps()]
    assert names == ["collect_images", "pairwise_detection", "write_report"]


def test_training_pipeline_steps() -> None:
    from src.pipelines.train_pipeline import TrainingPipeline

    p = TrainingPipeline(training_config_path="configs/training_config.yaml", output_dir=None)
    names = [s.name for s in p.steps()]
    assert names == ["load_configs", "init_trainer", "run_training", "evaluate"]


def test_inference_pipeline_runs_to_completion_with_not_implemented() -> None:
    """End-to-end smoke: load + enhance + detect, with detect raising NotImplementedError.

    The pipeline should capture the error and still return a populated context.
    """
    from src.pipelines.inference_pipeline import InferencePipeline

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    p = InferencePipeline(
        image=img,
        model_path="outputs/models/best.pt",
        enhancement_method="clahe",
        output_dir=None,
    )
    ctx = p.run()
    # Image was loaded.
    assert ctx.artifacts.get("image_raw") is not None
    # Enhancement ran.
    assert ctx.artifacts.get("image_enhanced") is not None
    # Detect raised; pipeline captured the error instead of crashing.
    assert any("Detector.predict" in e or "not yet implemented" in e for e in ctx.errors)
