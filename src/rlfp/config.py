"""Configuration loading utilities."""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


def _default_run_id() -> str:
    return dt.datetime.utcnow().strftime("%Y%m%d-%H%M%S")


class TrackingConfig(BaseModel):
    """Configuration for experiment tracking."""

    backend: Literal["mlflow", "wandb", "none"] = "mlflow"
    experiment_name: str = "rlfp"
    mlflow_tracking_uri: str = "file:./artifacts/mlruns"
    wandb_project: str | None = None
    wandb_entity: str | None = None


class CostConfig(BaseModel):
    """Configuration for GPU/token cost tracking."""

    gpu_type: str = "A10"
    gpu_cost_map: dict[str, float] = Field(
        default_factory=lambda: {"A10": 0.6, "A100": 3.2, "L4": 0.35}
    )
    override_gpu_cost: float | None = None

    def gpu_hourly_rate(self) -> float:
        if self.override_gpu_cost is not None:
            return self.override_gpu_cost
        return self.gpu_cost_map.get(self.gpu_type, 0.0)


class DataConfig(BaseModel):
    """Configuration for dataset ingestion and filtering."""

    dataset_name: str | None = "tatsu-lab/alpaca"
    data_file: str | None = None
    split: str = "train"
    limit: int | None = 1000
    min_prompt_tokens: int = 1
    max_prompt_tokens: int = 512
    min_response_tokens: int = 1
    max_response_tokens: int = 512
    dedup: bool = False
    output_dir: str = "artifacts/data"

    @model_validator(mode="after")
    def _validate_source(self) -> DataConfig:
        if not self.dataset_name and not self.data_file:
            raise ValueError("Either dataset_name or data_file must be provided.")
        return self


class LoraConfig(BaseModel):
    """LoRA specific knobs."""

    r: int = 16
    alpha: int = 32
    dropout: float = 0.05


class QLoraConfig(BaseModel):
    """QLoRA specific knobs."""

    r: int = 32
    alpha: int = 16
    dropout: float = 0.05
    bits: int = 4


class TrainConfig(BaseModel):
    """Training configuration shared by LoRA/QLoRA."""

    run_id: str = Field(default_factory=_default_run_id)
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    strategy: Literal["lora", "qlora"] = "lora"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    max_seq_length: int = 512
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 100
    num_workers: int = 1
    use_gpu: bool = True
    resources_per_worker: dict[str, Any] | None = None
    output_dir: str = "artifacts/models"
    merge_adapters: bool = False
    data_path: str | None = None
    lora: LoraConfig = Field(default_factory=LoraConfig)
    qlora: QLoraConfig = Field(default_factory=QLoraConfig)


class EvalConfig(BaseModel):
    """Evaluation configuration."""

    run_id: str = Field(default_factory=_default_run_id)
    seed: int = 42
    data_path: str = "artifacts/data/latest/filtered.jsonl"
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    adapter_path: str = "artifacts/models/latest/checkpoint-final"
    num_samples: int = 32
    max_new_tokens: int = 128
    temperature: float = 0.7
    judge_model: str = "gpt-3.5-turbo"
    local_judge_model: str = "sshleifer/tiny-gpt2"
    openai_api_base: str | None = None


class PipelineConfig(BaseModel):
    """Top-level configuration shared across commands."""

    run_id: str = Field(default_factory=_default_run_id)
    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    cost: CostConfig = Field(default_factory=CostConfig)

    def resolved_train(self) -> TrainConfig:
        train_cfg = copy.deepcopy(self.train)
        train_cfg.run_id = self.run_id
        if train_cfg.data_path is None:
            train_cfg.data_path = str(Path(self.data.output_dir) / self.run_id / "filtered.jsonl")
        return train_cfg

    def resolved_eval(self) -> EvalConfig:
        eval_cfg = copy.deepcopy(self.eval)
        eval_cfg.run_id = self.run_id
        return eval_cfg


def load_yaml_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_dict(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def apply_overrides_from_cli(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dotted-path overrides of the form key.sub=value."""

    if not overrides:
        return config

    def _set(dct: dict[str, Any], path: list[str], val: Any) -> None:
        current = dct
        for part in path[:-1]:
            if part not in current or not isinstance(current[part], dict):
                current[part] = {}
            current = current[part]
        current[path[-1]] = val

    cfg = copy.deepcopy(config)
    for raw in overrides:
        if "=" not in raw:
            raise ValueError(f"Override '{raw}' is missing '='.")
        key, raw_val = raw.split("=", 1)
        _set(cfg, key.split("."), yaml.safe_load(raw_val))
    return cfg


def load_pipeline_config(path: str, overrides: list[str] | None = None) -> PipelineConfig:
    base_cfg = load_yaml_config(path)
    merged_cfg = apply_overrides_from_cli(base_cfg, overrides)
    return PipelineConfig(**merged_cfg)
