"""LLM-as-judge utilities."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from openai import OpenAI
from transformers import pipeline

from rlfp.evaluation.prompts import JUDGE_PROMPT
from rlfp.utils.io import ensure_dir

logger = logging.getLogger(__name__)


def _openai_client(api_base: str | None = None) -> OpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key, base_url=api_base)


def _judge_with_openai(
    prompts: list[str],
    base_outputs: list[str],
    tuned_outputs: list[str],
    model: str,
    api_base: str | None,
) -> list[str]:
    client = _openai_client(api_base)
    if client is None:
        return []
    choices: list[str] = []
    for p, a, b in zip(prompts, base_outputs, tuned_outputs, strict=False):
        prompt = JUDGE_PROMPT.format(prompt=p, answer_a=a, answer_b=b)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1,
        )
        content = resp.choices[0].message.content.strip().upper()
        vote = content[0] if content else "T"
        choices.append(vote if vote in {"A", "B", "T"} else "T")
    return choices


def _judge_locally(
    prompts: list[str],
    base_outputs: list[str],
    tuned_outputs: list[str],
    local_model: str,
) -> list[str]:
    generator = pipeline("text-generation", model=local_model, max_new_tokens=2)
    choices: list[str] = []
    for p, a, b in zip(prompts, base_outputs, tuned_outputs, strict=False):
        prompt = JUDGE_PROMPT.format(prompt=p, answer_a=a, answer_b=b)
        output = generator(prompt)[0]["generated_text"].upper()
        vote = "B" if "B" in output else ("A" if "A" in output else "T")
        choices.append(vote)
    return choices


def score_choices(choices: list[str]) -> dict[str, float]:
    total = len(choices)
    wins = choices.count("B")
    ties = choices.count("T")
    losses = choices.count("A")
    return {
        "win_rate": wins / total if total else 0.0,
        "tie_rate": ties / total if total else 0.0,
        "loss_rate": losses / total if total else 0.0,
    }


def judge_responses(
    prompts: list[str],
    base_outputs: list[str],
    tuned_outputs: list[str],
    judge_model: str,
    local_judge_model: str,
    api_base: str | None,
    run_id: str,
    artifact_root: str = "artifacts/eval",
) -> dict[str, float]:
    """Run LLM-as-judge, falling back to a local tiny model."""

    choices = _judge_with_openai(prompts, base_outputs, tuned_outputs, judge_model, api_base)
    if not choices:
        logger.info("No OpenAI credentials found; using local judge: %s", local_judge_model)
        choices = _judge_locally(prompts, base_outputs, tuned_outputs, local_judge_model)

    scores = score_choices(choices)
    report = {
        "choices": choices,
        "scores": scores,
        "judge_model": judge_model,
        "local_judge_model": local_judge_model,
    }
    output_dir = ensure_dir(Path(artifact_root) / run_id)
    report_path = output_dir / "judge_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return scores
