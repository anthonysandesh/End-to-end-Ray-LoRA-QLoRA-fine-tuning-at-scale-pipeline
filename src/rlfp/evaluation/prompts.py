"""Reusable prompt templates."""

JUDGE_PROMPT = """You are a judge comparing two model outputs.
Given the user prompt and two answers (A from the base model, B from the fine-tuned model),
return one token: A if A is better, B if B is better, or T if they tie.

Prompt:
{prompt}

Answer A:
{answer_a}

Answer B:
{answer_b}
"""
