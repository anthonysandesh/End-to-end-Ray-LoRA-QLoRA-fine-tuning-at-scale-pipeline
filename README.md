# ray-lora-ft-pipeline

Production-ready, reproducible LoRA/QLoRA fine-tuning with Ray Train. Runs on a single GPU laptop or scales out on a Ray cluster with the same configs.

## Architecture
```
            +-----------------------+
            |  configs/*.yaml       |
            +-----------+-----------+
                        |
                        v
  +--------- data ingest & filter (rlfp data ingest) ---------+
  | Hugging Face or local JSONL -> filtering/dedup -> artifacts/data/<run_id> |
  +-----------------------+-----------------------------------+
                          |
                          v
        +--------- Ray Train (LoRA/QLoRA) ----------+
        | scaling_config(num_workers,use_gpu)       |
        | HF Transformers + PEFT + bitsandbytes     |
        | checkpoints -> artifacts/models/<run_id>  |
        +-------------------+-----------------------+
                            |
                            v
      +----------- evaluation (rlfp eval) ------------+
      | offline metrics + generation + LLM-as-judge   |
      | reports -> artifacts/eval/<run_id>            |
      +----------------+------------------------------+
                       |
                       v
        +--------- tracking & cost ------------------+
        | MLflow / W&B logging                       |
        | cost_report.json (GPU hours + tokens)      |
        +--------------------------------------------+
```

## Quickstart (local single GPU)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install  # optional

# 1) ingest + filter dataset
rlfp data ingest --config configs/train_lora.yaml

# 2) train LoRA locally
rlfp train --config configs/train_lora.yaml

# 3) evaluate with offline + LLM judge
rlfp eval --config configs/eval.yaml

# 4) summarize costs + checkpoints
rlfp report demo-lora
```

### Ray cluster quickstart
```bash
# On head node
ray start --head

# On workers
ray start --address '<head-ip>:6379'

# Then run training from head with more workers
rlfp train --config configs/train_lora.yaml --override train.num_workers=4 train.use_gpu=true
```

### Example runs
- LoRA (default): `rlfp train --config configs/train_lora.yaml`
- QLoRA: `rlfp train --config configs/train_qlora.yaml`
- Override model/dataset: `rlfp train --config configs/train_lora.yaml --override train.model_name='google/gemma-2b' data.dataset_name='tatsu-lab/alpaca'`

## Repository layout
- `src/rlfp`: CLI, configs, data ingest, Ray Train orchestration, evaluation, tracking, utils.
- `configs/*.yaml`: ready-to-run LoRA and QLoRA configs; eval config.
- `scripts/`: thin wrappers to run CLI without installation.
- `artifacts/`: outputs (data, models, eval, costs).
- `tests/`: unit tests for cost/token counting, filtering, and CLI smoke.

## Reproducibility
- Python 3.10+, pinned dependencies in `requirements*.txt`.
- Config-driven runs (YAML + CLI overrides); snapshot saved with each artifact.
- Deterministic seeds via `rlfp.utils.seed`.
- CI: `ruff` lint + `pytest` (see `.github/workflows/ci.yml`).

## How cost is computed
- GPU hours = wall-clock seconds × num_gpus / 3600.
- Cost = GPU hours × hourly rate from `cost.gpu_cost_map` (override with `cost.override_gpu_cost`).
- Tokens:
  - Training tokens counted from filtered dataset before training.
  - Eval tokens counted from generated responses.
- Output written to `artifacts/costs/<run_id>/cost_report.json`.

## Plug in your own dataset or model
- Point to any HF dataset: `--override data.dataset_name='my/dataset' data.split='train'`.
- Use local JSONL: `--override data.dataset_name=null data.data_file=/path/to/data.jsonl`.
- Model swap: `--override train.model_name='meta-llama/Llama-2-7b-hf'`.
- Adjust LoRA/QLoRA knobs: `train.lora.*` or `train.qlora.*`.
- All overrides support dotted `key=value` notation.

## Evaluation harness
- Offline metrics: exact match + ROUGE-L on held-out slice.
- Generation: base vs fine-tuned outputs on sampled prompts.
- LLM-as-judge: OpenAI-compatible endpoint (env `OPENAI_API_KEY`, optional `eval.openai_api_base`) or fallback to a local tiny HF model (`eval.local_judge_model`).
- Reports under `artifacts/eval/<run_id>/`.

## Scaling notes
- `train.num_workers`, `train.use_gpu`, and `train.resources_per_worker` feed Ray's `ScalingConfig`.
- Gradient accumulation + small batch defaults enable single-GPU finetuning; increase workers + batch for throughput.
- Set `RAY_ADDRESS` to attach to an existing cluster or let `ray.init()` start locally.

