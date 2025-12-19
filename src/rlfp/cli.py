"""Command line interface for Ray LoRA fine-tuning pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from rlfp.config import PipelineConfig, load_pipeline_config
from rlfp.utils.io import ensure_dir, write_json
from rlfp.utils.seed import set_seed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = typer.Typer(help="Fine-tuning at scale with Ray + LoRA/QLoRA.")
data_app = typer.Typer(help="Data ingestion commands.")
app.add_typer(data_app, name="data")

DEFAULT_TRAIN_CONFIG_OPTION = typer.Option("configs/train_lora.yaml", help="Path to YAML config.")
DEFAULT_EVAL_CONFIG_OPTION = typer.Option("configs/eval.yaml", help="Path to eval YAML config.")
DEFAULT_OVERRIDE_OPTION = typer.Option(
    None, "--override", "-o", help="Override config via dotted paths key=value."
)


def _print_summary(title: str, payload: dict) -> None:
    typer.echo(f"=== {title} ===")
    for k, v in payload.items():
        typer.echo(f"{k}: {v}")


@data_app.command("ingest")
def ingest_command(
    config: Path = DEFAULT_TRAIN_CONFIG_OPTION,
    override: list[str] | None = DEFAULT_OVERRIDE_OPTION,
) -> None:
    """Load + filter dataset and write artifacts."""

    try:
        pipeline_cfg = load_pipeline_config(str(config), overrides=override)
    except Exception as exc:  # pragma: no cover - validation layer
        raise typer.Exit(code=1) from exc

    from rlfp.data.filter import filter_rows, persist_filtered_dataset
    from rlfp.data.loader import iter_formatted, load_dataset

    data_cfg = pipeline_cfg.data
    rows = load_dataset(data_cfg.dataset_name, data_cfg.data_file, data_cfg.split, data_cfg.limit)
    formatted_rows = list(iter_formatted(rows))
    filtered, stats = filter_rows(
        formatted_rows,
        tokenizer_name=pipeline_cfg.train.model_name,
        min_prompt_tokens=data_cfg.min_prompt_tokens,
        max_prompt_tokens=data_cfg.max_prompt_tokens,
        min_response_tokens=data_cfg.min_response_tokens,
        max_response_tokens=data_cfg.max_response_tokens,
        dedup=data_cfg.dedup,
    )
    artifacts = persist_filtered_dataset(
        run_id=pipeline_cfg.run_id,
        output_root=data_cfg.output_dir,
        rows=filtered,
        stats=stats,
        config_snapshot=pipeline_cfg.model_dump(),
    )
    _print_summary("Data ingest complete", {"kept": stats["kept"], "total": stats["total"]})
    typer.echo(json.dumps(artifacts, indent=2))


@app.command("train")
def train_command(
    config: Path = DEFAULT_TRAIN_CONFIG_OPTION,
    override: list[str] | None = DEFAULT_OVERRIDE_OPTION,
) -> None:
    """Launch training job on Ray."""

    try:
        pipeline_cfg: PipelineConfig = load_pipeline_config(str(config), overrides=override)
    except Exception as exc:  # pragma: no cover - validation layer
        raise typer.Exit(code=1) from exc

    from rlfp.train.ray_trainer import run_training

    result = run_training(pipeline_cfg)
    _print_summary("Training complete", {"checkpoint": result["checkpoint_dir"]})


@app.command("eval")
def eval_command(
    config: Path = DEFAULT_EVAL_CONFIG_OPTION,
    override: list[str] | None = DEFAULT_OVERRIDE_OPTION,
) -> None:
    """Run offline + LLM-judge evaluation."""

    try:
        pipeline_cfg = load_pipeline_config(str(config), overrides=override)
    except Exception as exc:
        raise typer.Exit(code=1) from exc

    from transformers import AutoTokenizer

    from rlfp.evaluation.generation import run_generation_eval
    from rlfp.evaluation.judge import judge_responses
    from rlfp.evaluation.offline_metrics import offline_eval
    from rlfp.tracking.cost import CostTracker, save_cost_report
    from rlfp.tracking.mlflow_tracker import init_tracker
    from rlfp.tracking.token_count import count_eval_tokens

    eval_cfg = pipeline_cfg.resolved_eval()
    set_seed(eval_cfg.seed)
    tracker = init_tracker(pipeline_cfg.tracking, pipeline_cfg.run_id)

    generations = run_generation_eval(
        data_path=eval_cfg.data_path,
        base_model_name=eval_cfg.base_model,
        adapter_path=eval_cfg.adapter_path,
        num_samples=eval_cfg.num_samples,
        max_new_tokens=eval_cfg.max_new_tokens,
        temperature=eval_cfg.temperature,
    )

    offline = offline_eval(generations["tuned_outputs"], generations["references"])
    judge_scores = judge_responses(
        prompts=generations["prompts"],
        base_outputs=generations["base_outputs"],
        tuned_outputs=generations["tuned_outputs"],
        judge_model=eval_cfg.judge_model,
        local_judge_model=eval_cfg.local_judge_model,
        api_base=eval_cfg.openai_api_base,
        run_id=pipeline_cfg.run_id,
    )

    tokenizer_source = eval_cfg.adapter_path or eval_cfg.base_model
    eval_tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

    cost_tracker = CostTracker(pipeline_cfg.cost, num_gpus=0)
    cost_tracker.record_eval_tokens(
        count_eval_tokens(generations["tuned_outputs"], tokenizer=eval_tokenizer)
    )
    report = cost_tracker.build_report(wall_time_seconds=0.0)
    cost_path = save_cost_report(report, run_id=eval_cfg.run_id)

    output_dir = ensure_dir(Path("artifacts/eval") / eval_cfg.run_id)
    report_path = output_dir / "eval_report.json"
    payload = {"offline_metrics": offline, "judge": judge_scores, "cost_report": cost_path}
    write_json(report_path, payload)
    tracker.log_metrics({**offline, **judge_scores})
    tracker.log_artifact(str(report_path))
    tracker.finish()

    _print_summary(
        "Evaluation complete",
        {"offline": offline, "judge": judge_scores, "report": str(report_path)},
    )


@app.command("report")
def report_command(
    run_id: str = typer.Argument(..., help="Run ID to summarize."),
) -> None:
    """Print a quick summary combining cost + artifacts."""

    cost_path = Path("artifacts/costs") / run_id / "cost_report.json"
    summary_path = Path("artifacts/models") / run_id / "training_summary.json"
    report: dict = {}
    if cost_path.exists():
        report["cost_report"] = json.loads(cost_path.read_text())
    if summary_path.exists():
        report["training_summary"] = json.loads(summary_path.read_text())
    if not report:
        typer.echo(f"No report artifacts found for run {run_id}", err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps(report, indent=2))


if __name__ == "__main__":
    app()
