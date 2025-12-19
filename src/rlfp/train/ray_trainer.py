"""Ray-powered training orchestrator for LoRA / QLoRA."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import datasets
import ray
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from ray import train as ray_train
from ray.air import Checkpoint, RunConfig
from ray.air.config import CheckpointConfig, ScalingConfig
from ray.train.torch import TorchTrainer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from rlfp.config import PipelineConfig, TrainConfig
from rlfp.tracking.cost import CostTracker, save_cost_report
from rlfp.tracking.mlflow_tracker import init_tracker
from rlfp.tracking.token_count import count_train_tokens
from rlfp.utils.io import ensure_dir, read_jsonl, write_json
from rlfp.utils.seed import set_seed

logger = logging.getLogger(__name__)


def _load_rows(path: str) -> list[dict[str, str]]:
    if not Path(path).exists():
        raise FileNotFoundError(f"Training data not found: {path}")
    return read_jsonl(path)


def _prepare_dataset(
    data_path: str, tokenizer: AutoTokenizer, max_seq_length: int
) -> tuple[datasets.Dataset, datasets.Dataset, list[dict[str, str]]]:
    rows = _load_rows(data_path)
    dataset = datasets.Dataset.from_list(rows)

    def _format(example: dict[str, str]) -> str:
        prompt = example.get("instruction", "")
        if example.get("input"):
            prompt = f"{prompt}\n{example['input']}"
        return f"{prompt}\n{example.get('output', '')}"

    def tokenize_fn(example: dict[str, str]) -> dict[str, Any]:
        text = _format(example)
        tokenized = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized = dataset.map(tokenize_fn, remove_columns=dataset.column_names)
    split = tokenized.train_test_split(test_size=0.05, seed=42)
    return split["train"], split["test"], rows


def _build_model(train_cfg: TrainConfig, tokenizer: AutoTokenizer):
    quant_config = None
    if train_cfg.strategy == "qlora":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="bfloat16",
        )
    model = AutoModelForCausalLM.from_pretrained(
        train_cfg.model_name,
        quantization_config=quant_config,
        device_map="auto" if quant_config else None,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_cfg = train_cfg.lora if train_cfg.strategy == "lora" else train_cfg.qlora
    peft_cfg = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        bias="none",
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    if train_cfg.strategy == "qlora":
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_cfg)
    return model


def _training_loop(config: dict[str, Any]) -> None:
    """Executed on each Ray worker."""

    train_cfg = TrainConfig(**config["train_config"])
    set_seed(config.get("seed", 42))
    tokenizer = AutoTokenizer.from_pretrained(train_cfg.model_name)
    train_ds, eval_ds, rows = _prepare_dataset(
        data_path=train_cfg.data_path,
        tokenizer=tokenizer,
        max_seq_length=train_cfg.max_seq_length,
    )
    model = _build_model(train_cfg, tokenizer)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    output_dir = os.path.join(train_cfg.output_dir, train_cfg.run_id)
    ensure_dir(output_dir)
    use_bf16 = train_cfg.use_gpu and torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.num_train_epochs,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        learning_rate=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        warmup_ratio=train_cfg.warmup_ratio,
        logging_steps=train_cfg.logging_steps,
        save_steps=train_cfg.save_steps,
        report_to="none",
        bf16=use_bf16,
        fp16=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    metrics = trainer.evaluate()
    checkpoint_dir = os.path.join(output_dir, "checkpoint-final")
    trainer.save_model(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    if train_cfg.merge_adapters:
        merged_dir = os.path.join(output_dir, "merged")
        trainer.model.merge_and_unload()
        trainer.model.save_pretrained(merged_dir)

    token_count = count_train_tokens(rows, tokenizer)
    payload = {
        "eval_loss": metrics.get("eval_loss", 0.0),
        "checkpoint_dir": checkpoint_dir,
        "train_tokens": token_count,
    }
    ray_train.report(payload, checkpoint=Checkpoint.from_directory(checkpoint_dir))


def run_training(pipeline_cfg: PipelineConfig) -> dict[str, Any]:
    """Entry point used by the CLI."""

    train_cfg = pipeline_cfg.resolved_train()
    set_seed(pipeline_cfg.seed)
    tracker = init_tracker(pipeline_cfg.tracking, pipeline_cfg.run_id)
    num_gpus = train_cfg.num_workers if train_cfg.use_gpu else 0
    cost_tracker = CostTracker(pipeline_cfg.cost, num_gpus=num_gpus)
    cost_tracker.start()

    scaling = ScalingConfig(
        num_workers=train_cfg.num_workers,
        use_gpu=train_cfg.use_gpu,
        resources_per_worker=train_cfg.resources_per_worker,
    )
    run_config = RunConfig(
        name=train_cfg.run_id,
        storage_path=train_cfg.output_dir,
        checkpoint_config=CheckpointConfig(num_to_keep=1),
    )

    trainer = TorchTrainer(
        train_loop_per_worker=_training_loop,
        train_loop_config={
            "train_config": train_cfg.model_dump(),
            "seed": pipeline_cfg.seed,
        },
        scaling_config=scaling,
        run_config=run_config,
    )

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)

    start_time = time.time()
    result = trainer.fit()
    wall_time = time.time() - start_time
    cost_tracker.stop()

    metrics = result.metrics or {}
    checkpoint_dir = train_cfg.output_dir
    if result.checkpoint is not None:
        checkpoint_dir = result.checkpoint.to_directory(
            Path(train_cfg.output_dir) / train_cfg.run_id / "checkpoint-ray"
        )

    tracker.log_params(train_cfg.model_dump())
    tracker.log_metrics({"wall_time_seconds": wall_time, **metrics})

    token_count = metrics.get("train_tokens", 0)
    cost_tracker.record_train_tokens(token_count if isinstance(token_count, int) else 0)
    cost_report = cost_tracker.build_report(wall_time_seconds=wall_time)
    cost_path = save_cost_report(cost_report, run_id=train_cfg.run_id)
    tracker.log_artifact(cost_path)
    tracker.finish()

    summary_path = Path(train_cfg.output_dir) / train_cfg.run_id / "training_summary.json"
    ensure_dir(summary_path.parent)
    write_json(summary_path, {"metrics": metrics, "checkpoint_dir": checkpoint_dir})

    logger.info("Training finished. Checkpoint: %s", checkpoint_dir)
    return {"metrics": metrics, "checkpoint_dir": checkpoint_dir, "cost_report": cost_path}
