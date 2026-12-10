"""Evaluation: greedy accuracy and unbiased pass@k.

pass@k answers the research question "does RL teach new skills or just make
the model pick the right one more often?". If RL only *sharpens*, pass@1 goes
up but pass@k at large k stays flat (or drops) versus the base model.
"""
from __future__ import annotations

import math

import torch

from .policy import generate_rollouts
from .tasks import get_task


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


@torch.no_grad()
def evaluate(model, tokenizer, problems: list[dict], n_samples: int = 1, ks=(1,),
             temperature: float = 1.0, max_new_tokens: int = 512, batch_prompts: int = 16,
             max_prompt_len: int = 512, task: str = "gsm8k") -> dict:
    """n_samples=1 -> greedy decoding. n_samples>1 -> sampled, reports pass@k."""
    t = get_task(task)
    was_training = model.training
    model.eval()
    greedy = n_samples == 1
    counts = []
    lengths = []
    for i in range(0, len(problems), batch_prompts):
        chunk = problems[i:i + batch_prompts]
        roll = generate_rollouts(model, tokenizer, [t.messages(p) for p in chunk],
                                 group_size=n_samples, max_new_tokens=max_new_tokens,
                                 temperature=temperature, do_sample=not greedy,
                                 max_prompt_len=max_prompt_len)
        lengths += roll.completion_mask.sum(dim=1).tolist()
        golds = [p["gold"] for p in chunk for _ in range(n_samples)]
        ok = t.rewards(roll.texts, golds)
        for j in range(len(chunk)):
            counts.append(int(sum(ok[j * n_samples:(j + 1) * n_samples])))
    if was_training:
        model.train()
    res = {"n_problems": len(problems), "n_samples": n_samples,
           "mean_completion_tokens": sum(lengths) / max(len(lengths), 1)}
    for k in ks:
        if k <= n_samples:
            res[f"pass@{k}"] = sum(pass_at_k(n_samples, c, k) for c in counts) / len(counts)
    res["per_problem_correct"] = counts
    return res
