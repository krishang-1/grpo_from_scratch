"""Rollouts and per-token log-probs.

The single most common silent bug in hand-written GRPO is a mismatch between
the log-probs the sampler *used* and the log-probs the trainer *recomputes*
(left-padding + wrong position ids, an off-by-one in the logit slice, a
temperature applied in one place but not the other). tests/test_policy.py
checks that these two agree to ~1e-5.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass

import torch


@dataclass
class Rollout:
    input_ids: torch.Tensor        # [N, P + C] prompt (left-padded) + completion
    attention_mask: torch.Tensor   # [N, P + C]
    completion_mask: torch.Tensor  # [N, C] 1 up to and including first EOS
    n_completion: int              # C
    texts: list[str]               # decoded completions
    truncated: torch.Tensor        # [N] bool, no EOS within max_new_tokens


def eos_ids(tokenizer, model) -> set[int]:
    ids = set()
    for src in (tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if src is None:
            continue
        ids.update(src if isinstance(src, (list, tuple)) else [src])
    return ids


def completion_mask_from_ids(completion: torch.Tensor, eos: set[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """1 for tokens up to and including the first EOS; everything after is 0."""
    is_eos = torch.zeros_like(completion, dtype=torch.bool)
    for e in eos:
        is_eos |= completion == e
    has_eos = is_eos.any(dim=1)
    first = torch.where(has_eos, is_eos.int().argmax(dim=1), torch.full_like(has_eos, completion.size(1), dtype=torch.long))
    pos = torch.arange(completion.size(1), device=completion.device).unsqueeze(0)
    mask = (pos <= first.unsqueeze(1)).long()
    return mask, ~has_eos


def encode_prompts(tokenizer, messages_batch: list[list[dict]], max_prompt_len: int, device) -> dict:
    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]
    tokenizer.padding_side = "left"
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                    max_length=max_prompt_len, add_special_tokens=False)
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def generate_rollouts(model, tokenizer, messages_batch, group_size: int, max_new_tokens: int,
                      temperature: float = 1.0, top_p: float = 1.0, do_sample: bool = True,
                      max_prompt_len: int = 512, return_logits: bool = False):
    """Sample `group_size` completions per prompt. Rows for one prompt are contiguous."""
    device = next(model.parameters()).device
    enc = encode_prompts(tokenizer, messages_batch, max_prompt_len, device)
    eos = eos_ids(tokenizer, model)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        num_return_sequences=group_size,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=sorted(eos),
        return_dict_in_generate=True,
        output_logits=return_logits,
    )
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=0)
    out = model.generate(**enc, **gen_kwargs)
    seqs = out.sequences
    P = enc["input_ids"].size(1)
    completion = seqs[:, P:]
    cmask, truncated = completion_mask_from_ids(completion, eos)

    # drop trailing columns that are padding for every row
    keep = int(cmask.sum(dim=1).max().item()) if cmask.numel() else 0
    keep = max(keep, 1)
    completion, cmask = completion[:, :keep], cmask[:, :keep]
    prompt_ids = seqs[:, :P]
    prompt_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)

    texts = tokenizer.batch_decode(completion.masked_fill(cmask == 0, tokenizer.pad_token_id),
                                   skip_special_tokens=True)
    roll = Rollout(
        input_ids=torch.cat([prompt_ids, completion], dim=1),
        attention_mask=torch.cat([prompt_mask, cmask], dim=1),
        completion_mask=cmask,
        n_completion=completion.size(1),
        texts=texts,
        truncated=truncated,
    )
    if return_logits:
        logits = torch.stack(out.logits, dim=1)[:, :keep]  # [N, C, V]
        return roll, logits
    return roll


def _supports_logits_to_keep(model) -> str | None:
    params = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    return None


def per_token_logps(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                    n_completion: int, temperature: float = 1.0) -> torch.Tensor:
    """log pi(token_t | prefix) for the last `n_completion` tokens of each row. [B, C], fp32."""
    position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    kwargs = dict(input_ids=input_ids, attention_mask=attention_mask,
                  position_ids=position_ids, use_cache=False)
    keep_arg = _supports_logits_to_keep(model)
    if keep_arg:
        kwargs[keep_arg] = n_completion + 1
    logits = model(**kwargs).logits
    logits = logits[:, -(n_completion + 1):-1, :]  # position t predicts token t+1
    targets = input_ids[:, -n_completion:]
    out = []
    for row_logits, row_targets in zip(logits, targets):  # per row bounds peak memory (151k vocab)
        row = row_logits.float() / temperature
        out.append(row.gather(-1, row_targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(row, dim=-1))
    return torch.stack(out)
