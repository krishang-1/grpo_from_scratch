"""Time each phase of one GRPO step, to find where the ~80 s training phase goes.

    python scripts/profile_step.py --micro_batch_size 16
    python scripts/profile_step.py --micro_batch_size 8 --grad_checkpointing false

Phases timed (CUDA-synchronised): rollout generation, reward, reference log-probs,
and for the policy update: model forward, the log-prob head (log-softmax over the
151k vocab), loss, backward, optimizer step. Prints one JSON line.
"""
import json
import os
import sys
import time
from contextlib import contextmanager

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from grpo.advantages import group_advantages  # noqa: E402
from grpo.config import parse_config  # noqa: E402
from grpo.data import to_messages  # noqa: E402
from grpo.lora import adapters_disabled  # noqa: E402
from grpo.loss import aggregate_loss, grpo_per_token_loss  # noqa: E402
from grpo.policy import _supports_logits_to_keep, generate_rollouts  # noqa: E402
from grpo.trainer import Trainer  # noqa: E402


class Timer:
    def __init__(self, device):
        self.device, self.t = device, {}

    @contextmanager
    def __call__(self, name):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0


def forward_logits(model, ids, attn, C):
    pos = (attn.long().cumsum(-1) - 1).clamp(min=0)
    kw = dict(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False)
    arg = _supports_logits_to_keep(model)
    if arg:
        kw[arg] = C + 1
    return model(**kw).logits[:, -(C + 1):-1, :]


def logp_head(logits, targets, temperature):
    rows = []
    for rl, rt in zip(logits, targets):
        r = rl.float() / temperature
        rows.append(r.gather(-1, rt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(r, dim=-1))
    return torch.stack(rows)


def profile(tr: Trainer) -> dict:
    cfg, model, T = tr.cfg, tr.model, Timer(tr.device)
    problems = tr.sampler.next(cfg.prompts_per_step)
    model.eval()
    with T("rollout"):
        roll = generate_rollouts(model, tr.tok, [to_messages(p["question"]) for p in problems],
                                 cfg.group_size, cfg.max_new_tokens, cfg.temperature, cfg.top_p,
                                 max_prompt_len=cfg.max_prompt_len)
    with T("reward"):
        golds = [p["gold"] for p in problems for _ in range(cfg.group_size)]
        rewards = torch.tensor(tr.reward_fn(roll.texts, golds, None), dtype=torch.float32)
        adv, _ = group_advantages(rewards, cfg.group_size, cfg.adv_scale)
    ids, attn, cmask, C = roll.input_ids, roll.attention_mask, roll.completion_mask, roll.n_completion
    A = adv.to(tr.device)
    mb = cfg.micro_batch_size
    targets = ids[:, -C:]
    with torch.no_grad(), adapters_disabled(model):
        ref = []
        for i in range(0, ids.size(0), mb):
            with tr._autocast():
                with T("ref_forward"):
                    lg = forward_logits(model, ids[i:i + mb], attn[i:i + mb], C)
                with T("ref_logp_head"):
                    ref.append(logp_head(lg, targets[i:i + mb], cfg.temperature))
            del lg
        ref = torch.cat(ref)
    if tr.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    tr.opt.zero_grad(set_to_none=True)
    denom = cmask.sum().item()
    for i in range(0, ids.size(0), mb):
        sl = slice(i, i + mb)
        with tr._autocast():
            with T("policy_forward"):
                lg = forward_logits(model, ids[sl], attn[sl], C)
            with T("policy_logp_head"):
                new = logp_head(lg, targets[sl], cfg.temperature)
        with T("loss"):
            per_tok, _ = grpo_per_token_loss(new, None, ref[sl], A[sl], cmask[sl], cfg.clip_eps_low,
                                             cfg.clip_eps_high, cfg.beta)
            loss = aggregate_loss(per_tok, cmask[sl].float(), cfg.loss_agg, denom)
        with T("backward"):
            tr.scaler.scale(loss).backward()
        del lg, new, per_tok, loss
    with T("optimizer"):
        tr.scaler.unscale_(tr.opt)
        torch.nn.utils.clip_grad_norm_(tr.params, cfg.max_grad_norm)
        tr.scaler.step(tr.opt)
        tr.scaler.update()
    out = {k: round(v, 2) for k, v in T.t.items()}
    out["train_phase_total"] = round(sum(v for k, v in T.t.items() if k not in ("rollout", "reward")), 2)
    out.update(micro_batch_size=mb, grad_checkpointing=cfg.grad_checkpointing,
               n_seqs=int(ids.size(0)), seq_len=int(ids.size(1)), completion_len=C,
               attn_impl=getattr(model.config, "_attn_implementation", "?"),
               dtype=str(next(model.parameters()).dtype))
    if tr.device.type == "cuda":
        out["peak_mem_gb_train"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return out


if __name__ == "__main__":
    cfg = parse_config()
    cfg.eval_every, cfg.save_every, cfg.log_samples = 0, 0, 0
    tr = Trainer(cfg)
    profile(tr)  # warm-up step (CUDA kernels, allocator)
    print(json.dumps(profile(tr)), flush=True)
