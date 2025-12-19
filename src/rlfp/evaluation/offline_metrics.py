"""Offline evaluation metrics."""

from __future__ import annotations

from rouge_score import rouge_scorer


def exact_match(preds: list[str], labels: list[str]) -> float:
    assert len(preds) == len(labels), "Predictions and labels must have same length."
    matches = sum(
        1 for pred, label in zip(preds, labels, strict=False) if pred.strip() == label.strip()
    )
    return matches / len(preds) if preds else 0.0


def rouge_l(preds: list[str], labels: list[str]) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [
        scorer.score(label, pred)["rougeL"].fmeasure
        for pred, label in zip(preds, labels, strict=False)
    ]
    return sum(scores) / len(scores) if scores else 0.0


def offline_eval(preds: list[str], labels: list[str]) -> dict[str, float]:
    return {"exact_match": exact_match(preds, labels), "rougeL": rouge_l(preds, labels)}
