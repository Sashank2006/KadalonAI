"""End-to-end training pipeline.

Composes the data loader, the model trainer, and the evaluator into a single
runnable unit. Intended to be the entry point used by ``scripts/train.py``
once the YOLOv8 trainer is fully implemented.

Steps:
    1. Load and validate configs (training, model, data).
    2. Initialize the trainer and (optionally) a checkpoint to resume from.
    3. Run the training loop.
    4. Evaluate the best checkpoint on the test set.
    5. Persist metrics and the run summary.
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.pipelines.base import Pipeline, PipelineContext, Step
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.schemas import load_data_config, load_model_config, load_training_config

logger = get_logger(__name__)


class LoadConfigsStep(Step):
    name = "load_configs"

    def __init__(self, training_config_path: str) -> None:
        self.training_config_path = training_config_path

    def run(self, context: PipelineContext) -> PipelineContext:
        context.config["training"] = load_training_config(self.training_config_path).model_dump()
        data_path = context.config["training"]["paths"]["data_config"]
        model_path = context.config["training"]["paths"]["model_config"]
        context.config["data"] = load_data_config(data_path).model_dump()
        context.config["model"] = load_model_config(model_path).model_dump()
        return context


class InitTrainerStep(Step):
    name = "init_trainer"

    def run(self, context: PipelineContext) -> PipelineContext:
        from src.models.yolo_trainer import YOLOTrainer

        trainer = YOLOTrainer(
            config_path=self.training_config_path(context),
            model_variant=context.config["model"]["model"]["variant"],
        )
        context.artifacts["trainer"] = trainer
        return context

    @staticmethod
    def training_config_path(context: PipelineContext) -> str:
        # Stored on the trainer at construction time; this is a placeholder.
        return "configs/training_config.yaml"


class RunTrainingStep(Step):
    name = "run_training"

    def run(self, context: PipelineContext) -> PipelineContext:
        trainer = context.artifacts["trainer"]
        try:
            results = trainer.train()
        except NotImplementedError as exc:
            context.record_error(f"trainer.train() is not yet implemented: {exc}")
            return context
        context.metrics["training"] = results
        return context


class EvaluateStep(Step):
    name = "evaluate"

    def run(self, context: PipelineContext) -> PipelineContext:
        from src.models.evaluation import YOLOEvaluator

        evaluator = YOLOEvaluator(
            config_path="configs/training_config.yaml",
            model_path=context.config["training"]["evaluation"]["model_path"],
        )
        try:
            metrics = evaluator.evaluate()
        except NotImplementedError as exc:
            context.record_error(f"evaluator.evaluate() is not yet implemented: {exc}")
            return context
        context.metrics["evaluation"] = metrics
        return context


class TrainingPipeline(Pipeline):
    """The end-to-end training pipeline."""

    name = "training"

    def __init__(self, training_config_path: str, output_dir: str | None = None) -> None:
        super().__init__(output_dir=output_dir)
        self._training_config_path = training_config_path

    def steps(self) -> List[Step]:
        return [
            LoadConfigsStep(self._training_config_path),
            InitTrainerStep(),
            RunTrainingStep(),
            EvaluateStep(),
        ]


def run_training_pipeline(
    training_config_path: str = "configs/training_config.yaml",
    output_dir: str | None = None,
) -> PipelineContext:
    """Convenience entry point used by scripts/train.py."""
    pipeline = TrainingPipeline(training_config_path=training_config_path, output_dir=output_dir)
    return pipeline.run()
