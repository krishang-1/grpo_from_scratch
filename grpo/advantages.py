"""Group-relative advantages: the "G" and "R" in GRPO.

For each prompt we sample G completions. A completion's advantage is its
reward relative to its siblings: A_i = (r_i - mean(r)) / (std(r) + eps).
No value network: the group mean is the baseline.

Layout contract: rewards are flat [num_prompts * G], with each prompt's G
samples contiguous (this is what HF `generate(num_return_sequences=G)` gives).
"""
from __future__ import annotations

import torch


def group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    scale: str = "std",
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (advantages [N], zero_variance [N] bool).

    scale="std":  original GRPO (DeepSeekMath).
    scale="none": Dr. GRPO, mean-centering only; avoids up-weighting groups
                  whose rewards barely differ.
    zero_variance marks rows whose whole group got identical rewards; their
    advantage is exactly 0, so they contribute no policy gradient.
    """
    if rewards.dim() != 1 or rewards.numel() % group_size != 0:
        raise ValueError(f"rewards must be flat with length divisible by {group_size}")
    r = rewards.float().view(-1, group_size)
    mean = r.mean(dim=1, keepdim=True)
    centered = r - mean
    if scale == "std":
        std = r.std(dim=1, keepdim=True, unbiased=False)
        adv = centered / (std + eps)
    elif scale == "none":
        adv = centered
    else:
        raise ValueError(f"unknown advantage scale: {scale}")
    zero_var = (r.max(dim=1, keepdim=True).values == r.min(dim=1, keepdim=True).values)
    zero_var = zero_var.expand_as(r)
    adv = torch.where(zero_var, torch.zeros_like(adv), adv)
    return adv.reshape(-1), zero_var.reshape(-1)
