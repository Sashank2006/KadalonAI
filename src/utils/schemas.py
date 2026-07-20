"""Pydantic schemas for the YAML configuration files.

The schemas validate config structure at load time so a typo in a YAML key
becomes a clear error rather than a silent None at training time.

Usage:
    from src.utils.schemas import TrainingConfig, load_training_config
    cfg = load_training_config("configs/training_config.yaml")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

from src.utils.config import load_config


# ---------- data_config.yaml ----------

class ClassEntry(BaseModel):
    name: str
    id: Optional[int] = None


class ClassesBlock(BaseModel):
    names: List[str]
    source_mapping: Dict[str, int] = Field(default_factory=dict)


class ImageBlock(BaseModel):
    width: int = 640
    height: int = 640
    channels: int = 3
    format: Literal["BGR", "RGB"] = "BGR"


class LoadingBlock(BaseModel):
    extensions: List[str]
    num_workers: int = 4
    prefetch_factor: int = 2


class SplitsBlock(BaseModel):
    train: float
    val: float
    test: float
    seed: int = 42

    @model_validator(mode="after")
    def _check_sums_to_one(self) -> "SplitsBlock":
        total = self.train + self.val + self.test
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"splits must sum to 1.0; got {total}")
        return self


class DatasetBlock(BaseModel):
    name: str
    root: str
    raw_root: str
    processed_root: str
    external_root: str


class DataConfig(BaseModel):
    dataset: DatasetBlock
    splits: SplitsBlock
    classes: ClassesBlock
    image: ImageBlock = Field(default_factory=ImageBlock)
    loading: LoadingBlock


# ---------- model_config.yaml ----------

class ModelBlock(BaseModel):
    variant: Literal["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"] = "yolov8s"
    pretrained: bool = True
    num_classes: int = 2
    input_size: int = 640
    device: str = "cpu"


class TrainingBlock(BaseModel):
    epochs: int
    batch_size: int
    learning_rate: float
    optimizer: str = "Adam"
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: int = 2


class AugmentationBlock(BaseModel):
    pipeline: Literal["identity", "clahe", "full"] = "full"
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.0


class ModelConfig(BaseModel):
    model: ModelBlock
    training: TrainingBlock
    augmentation: AugmentationBlock = Field(default_factory=AugmentationBlock)


# ---------- training_config.yaml ----------

class PathsBlock(BaseModel):
    configs_dir: str
    data_config: str
    model_config: str


class TrainingCfgBlock(BaseModel):
    checkpoint_dir: str
    log_dir: str
    results_dir: str
    log_every_n_steps: int = 10
    save_every_n_epochs: int = 1
    resume_from: Optional[str] = None
    random_seed: int = 42


class EvaluationBlock(BaseModel):
    model_path: str
    test_data: str
    iou_threshold: float = 0.5
    conf_threshold: float = 0.25


class EnhancementBlock(BaseModel):
    default_method: Literal["clahe", "white_balance", "dark_channel_prior", "histogram_eq"] = "clahe"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)

    @field_validator("clahe_tile_grid", mode="before")
    @classmethod
    def _coerce_tile_grid(cls, v: Any) -> Tuple[int, int]:
        if isinstance(v, list) and len(v) == 2:
            return (int(v[0]), int(v[1]))
        if isinstance(v, tuple) and len(v) == 2:
            return (int(v[0]), int(v[1]))
        raise ValueError("clahe_tile_grid must be a 2-element list or tuple")


class LoggingBlock(BaseModel):
    level: str = "INFO"
    format: str = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"


class HardwareBlock(BaseModel):
    device: str = "cpu"
    num_workers: int = 4
    pin_memory: bool = False


class TrainingConfig(BaseModel):
    paths: PathsBlock
    training: TrainingCfgBlock
    evaluation: EvaluationBlock
    enhancement: EnhancementBlock
    logging: LoggingBlock = Field(default_factory=LoggingBlock)
    hardware: HardwareBlock = Field(default_factory=HardwareBlock)


# ---------- public loaders ----------

def load_data_config(path: str | Path) -> DataConfig:
    """Load and validate ``configs/data_config.yaml``."""
    return DataConfig(**load_config(path))


def load_model_config(path: str | Path) -> ModelConfig:
    """Load and validate ``configs/model_config.yaml``."""
    return ModelConfig(**load_config(path))


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load and validate ``configs/training_config.yaml``."""
    return TrainingConfig(**load_config(path))
