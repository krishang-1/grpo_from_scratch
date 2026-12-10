"""The GRPO objective, token by token.

Per completion token t of sample i:
    ratio_t = exp(logp_new_t - logp_old_t)
    surr_t  = min(ratio_t * A_i, clip(ratio_t, 1-eps_lo, 1+eps_hi) * A_i)
    kl_t    = exp(logp_ref_t - logp_new_t) - (logp_ref_t - logp_new_t) - 1   # k3 estimator, >= 0
    loss_t  = -(surr_t - beta * kl_t)

With one optimisation pass per batch (num_iterations=1), logp_old is just
logp_new.detach(), so ratio == 1 and clipping never fires; the gradient
reduces to -A_i * grad(logp_new_t). Clipping only matters when you reuse a
batch for more than one update.
"""
from __future__ import annotations

import torch


def grpo_per_token_loss(
    logp_new: torch.Tensor,          # [B, T]
    logp_old: torch.Tensor | None,   # [B, T] or None -> logp_new.detach()
    logp_ref: torch.Tensor | None,   # [B, T] or None when beta == 0
    advantages: torch.Tensor,        # [B]
    mask: torch.Tensor,              # [B, T] 1 for real completion tokens
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    beta: float = 0.04,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return (per-token loss [B, T], zeroed where mask == 0) and metrics."""
    if logp_old is None:
        logp_old = logp_new.detach()
    mask = mask.to(logp_new.dtype)
    adv = advantages.to(logp_new.dtype).unsqueeze(1)

    log_ratio = logp_new - logp_old
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)
    surr = torch.minimum(ratio * adv, clipped * adv)
    per_token = -surr

    metrics: dict[str, torch.Tensor] = {}
    if beta > 0.0:
        if logp_ref is None:
            raise ValueError("beta > 0 requires reference log-probs")
        d = logp_ref - logp_new
        kl = torch.exp(d) - d - 1.0
        per_token = per_token + beta * kl
        metrics["kl"] = _masked_mean(kl.detach(), mask)

    with torch.no_grad():
        is_clipped = ((ratio < 1.0 - clip_eps_low) & (adv < 0)) | ((ratio > 1.0 + clip_eps_high) & (adv > 0))
        metrics["clip_frac"] = _masked_mean(is_clipped.to(mask.dtype), mask)
        metrics["ratio_mean"] = _masked_mean(ratio.detach(), mask)

    return per_token * mask, metrics


def aggregate_loss(per_token: torch.Tensor, mask: torch.Tensor, mode: str, denom: float) -> torch.Tensor:
    """Reduce a micro-batch's per-token loss so that summing over micro-batches
    gives the loss of the whole batch.

    mode="token": sum over all tokens / total completion tokens in the batch
                  (DAPO-style; long and short answers weigh per token).
    mode="seq":   mean over each sequence's tokens, then sum / number of sequences
                  (original GRPO). Every sequence weighs the same, so each token
                  of a long completion gets less gradient than a token of a short
                  one: the length bias Dr. GRPO points out (long wrong answers
                  are penalised less per token).
    `denom` is the batch-level normaliser (total tokens, or total sequences).
    """
    if mode == "token":
        return per_token.sum() / denom
    if mode == "seq":
        lens = mask.sum(dim=1).clamp(min=1)
        return (per_token.sum(dim=1) / lens).sum() / denom
    raise ValueError(f"unknown loss aggregation: {mode}")


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1)
