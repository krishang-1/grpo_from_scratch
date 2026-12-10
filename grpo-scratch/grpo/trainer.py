"""The GRPO training loop.

One step:
  1. sample `prompts_per_step` problems, G completions each        (policy, no grad)
  2. score completions with the verifiable reward
  3. group-relative advantages; optionally drop zero-variance groups
  4. reference log-probs with adapters off (only if beta > 0)       (no grad)
  5. old log-probs (only if num_iterations > 1)                      (no grad)
  6. for mu in num_iterations: micro-batched clipped surrogate + KL, one optimizer step
  7. log; eval on dev every `eval_every`; checkpoint every `save_every`
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .advantages import group_advantages
from .config import GRPOConfig
from .data import PromptSampler, problem_id
from .evaluate import evaluate
from .lora import adapters_disabled, inject_lora, load_lora_state_dict, lora_parameters, lora_state_dict
from .loss import aggregate_loss, grpo_per_token_loss
from .policy import generate_rollouts, per_token_logps
from .rewards import gsm8k_reward, overlong_penalty
from .tasks import get_task


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "fp32" or device.type == "cpu":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    # bf16 only where the GPU has native bf16 tensor cores (Ampere, compute capability >= 8.0).
    # torch.cuda.is_bf16_supported() also returns True on a T4 (Turing, 7.5), where bf16 runs on a
    # slow fallback path: that silently put every December run in bf16 until profiling caught it.
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_policy(cfg: GRPOConfig, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = resolve_dtype(cfg.dtype, device)
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype)
    except TypeError:  # transformers < 4.56
        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=dtype)
    model.to(device)
    return model, tok


def prepare_model(model, cfg: GRPOConfig) -> int:
    n = inject_lora(model, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout)
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = True  # generate() runs in eval mode, where checkpointing is off
    return n


class Trainer:
    def __init__(self, cfg: GRPOConfig, model=None, tokenizer=None, train_problems=None,
                 dev_problems=None, reward_fn=None, device=None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(cfg.seed)
        if model is None:
            model, tokenizer = load_policy(cfg, self.device)
        self.model, self.tok = model, tokenizer
        self.device = next(self.model.parameters()).device  # an injected model decides; caught on Kaggle (CPU test model + visible GPU)
        self.n_lora_layers = prepare_model(self.model, cfg)
        self.task = get_task(cfg.task)
        if train_problems is None:
            kw = {"name": cfg.dataset} if cfg.dataset else {}
            train_problems, dev_problems, _ = self.task.load(cfg.dev_size, **kw)
        self.dev = (dev_problems or [])[: cfg.eval_problems]
        if cfg.train_ids:
            keep = set(json.load(open(cfg.train_ids)))
            before = len(train_problems)
            train_problems = [p for p in train_problems if problem_id(p["question"]) in keep]
            print(f"train_ids: kept {len(train_problems)} of {before} training problems", flush=True)
            if not train_problems:
                raise ValueError(f"{cfg.train_ids} matched no training problems")
        self.sampler = PromptSampler(train_problems, cfg.seed)
        if reward_fn is None and cfg.task == "gsm8k":
            reward_fn = lambda texts, golds, ids: gsm8k_reward(  # noqa: E731
                texts, golds, ids, fallback_last_number=cfg.fallback_last_number, format_bonus=cfg.format_bonus)
        self.reward_fn = reward_fn or (lambda texts, golds, ids: self.task.rewards(texts, golds))

        self.params = lora_parameters(self.model)
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.99))
        warm = max(cfg.warmup_steps, 1)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / warm))
        self.amp_dtype = next(self.model.parameters()).dtype
        self.use_amp = self.device.type == "cuda" and self.amp_dtype in (torch.float16, torch.bfloat16)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.step = 0
        self.out = Path(cfg.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(cfg.to_json())
        self._maybe_resume()

    # ------------------------------------------------------------------ checkpointing
    def _ckpt_dir(self) -> Path:
        return self.out / "checkpoint"

    def save(self) -> None:
        d = self._ckpt_dir()
        tmp = d.with_name("checkpoint.tmp")
        tmp.mkdir(parents=True, exist_ok=True)
        torch.save(lora_state_dict(self.model), tmp / "lora.pt")
        torch.save({
            "step": self.step,
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "sampler": self.sampler.state_dict(),
            "rng": {"py": random.getstate(), "np": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }, tmp / "state.pt")
        if d.exists():
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
        tmp.rename(d)  # atomic-ish swap: a Kaggle timeout mid-save can't corrupt the last good checkpoint
        if self.cfg.hub_repo:
            self._push_to_hub(d)

    def _push_to_hub(self, d: Path) -> None:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(self.cfg.hub_repo, private=True, exist_ok=True)
            api.upload_folder(folder_path=str(self.out), repo_id=self.cfg.hub_repo,
                              commit_message=f"step {self.step}")
        except Exception as e:  # never kill a run over a failed upload
            print(f"[hub] push failed at step {self.step}: {e}")

    def _maybe_resume(self) -> None:
        d = self._ckpt_dir()
        if not (d / "state.pt").exists():
            return
        load_lora_state_dict(self.model, torch.load(d / "lora.pt", map_location=self.device))
        s = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
        self.opt.load_state_dict(s["opt"])
        self.sched.load_state_dict(s["sched"])
        self.scaler.load_state_dict(s["scaler"])
        self.sampler.load_state_dict(s["sampler"])
        random.setstate(s["rng"]["py"])
        np.random.set_state(s["rng"]["np"])
        torch.set_rng_state(s["rng"]["torch"])
        if s["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(s["rng"]["cuda"])
        self.step = s["step"]
        print(f"[resume] continuing from step {self.step}")

    # ------------------------------------------------------------------ helpers
    def _autocast(self):
        if self.use_amp:
            return torch.autocast("cuda", dtype=self.amp_dtype)
        return torch.autocast("cpu", enabled=False)

    def _logps(self, ids, attn, n_completion) -> torch.Tensor:
        outs = []
        mb = self.cfg.micro_batch_size
        for i in range(0, ids.size(0), mb):
            with self._autocast():
                outs.append(per_token_logps(self.model, ids[i:i + mb], attn[i:i + mb], n_completion, self.cfg.temperature))
        return torch.cat(outs)

    def _log(self, name: str, row: dict) -> None:
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------ one step
    def train_step(self) -> dict:
        cfg = self.cfg
        t0 = time.time()
        problems = self.sampler.next(cfg.prompts_per_step)
        self.model.eval()
        roll = generate_rollouts(self.model, self.tok, [self.task.messages(p) for p in problems],
                                 cfg.group_size, cfg.max_new_tokens, cfg.temperature, cfg.top_p,
                                 max_prompt_len=cfg.max_prompt_len)
        t_roll = time.time() - t0

        golds = [p["gold"] for p in problems for _ in range(cfg.group_size)]
        comp_ids = [row[m.bool()].tolist() for row, m in zip(roll.input_ids[:, -roll.n_completion:], roll.completion_mask)]
        rewards = torch.tensor(self.reward_fn(roll.texts, golds, comp_ids), dtype=torch.float32)
        pen = torch.tensor(overlong_penalty(roll.completion_mask.sum(1).tolist(), cfg.max_new_tokens,
                                            cfg.overlong_buffer, cfg.overlong_factor), dtype=torch.float32)
        task_reward = rewards
        rewards = rewards + pen
        adv, zero_var = group_advantages(rewards, cfg.group_size, cfg.adv_scale)

        keep = ~zero_var if cfg.filter_zero_var else torch.ones_like(zero_var)
        metrics = {
            "step": self.step,
            "reward_mean": task_reward.mean().item(),
            "overlong_pen": pen.mean().item(),
            "reward_std": rewards.std().item() if rewards.numel() > 1 else 0.0,
            "frac_zero_var_groups": zero_var.float().mean().item(),
            "completion_len": roll.completion_mask.sum(1).float().mean().item(),
            "frac_truncated": roll.truncated.float().mean().item(),
            "lr": self.sched.get_last_lr()[0],
            "t_rollout": t_roll,
        }
        for i in range(min(cfg.log_samples, len(problems))):
            j = i * cfg.group_size
            self._log("samples.jsonl", {"step": self.step, "question": problems[i]["question"],
                                        "gold": problems[i]["gold"], "completion": roll.texts[j],
                                        "reward": rewards[j].item()})

        if keep.sum() == 0:  # every group unanimous: nothing to learn from this batch
            metrics.update(skipped=1, t_total=time.time() - t0)
            self.sched.step()
            return metrics

        idx = keep.nonzero(as_tuple=True)[0].to(self.device)
        ids, attn = roll.input_ids[idx], roll.attention_mask[idx]
        cmask, A = roll.completion_mask[idx], adv.to(self.device)[idx]
        C = roll.n_completion

        with torch.no_grad():
            ref = None
            if cfg.beta > 0:
                with adapters_disabled(self.model):
                    ref = self._logps(ids, attn, C)
            old = self._logps(ids, attn, C) if cfg.num_iterations > 1 else None

        self.model.train()
        denom = cmask.sum().item() if cfg.loss_agg == "token" else float(ids.size(0))
        mb = cfg.micro_batch_size
        agg = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0}
        for _ in range(cfg.num_iterations):
            self.opt.zero_grad(set_to_none=True)
            n_mb = 0
            for i in range(0, ids.size(0), mb):
                sl = slice(i, i + mb)
                with self._autocast():
                    new = per_token_logps(self.model, ids[sl], attn[sl], C, cfg.temperature)
                per_tok, m = grpo_per_token_loss(
                    new, None if old is None else old[sl], None if ref is None else ref[sl],
                    A[sl], cmask[sl], cfg.clip_eps_low, cfg.clip_eps_high, cfg.beta)
                loss = aggregate_loss(per_tok, cmask[sl].float(), cfg.loss_agg, denom)
                self.scaler.scale(loss).backward()
                agg["loss"] += loss.item()
                agg["kl"] += m.get("kl", torch.tensor(0.0)).item()
                agg["clip_frac"] += m["clip_frac"].item()
                n_mb += 1
            self.scaler.unscale_(self.opt)
            gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm).item()
            self.scaler.step(self.opt)
            self.scaler.update()
        self.sched.step()
        n_upd = cfg.num_iterations
        metrics.update(loss=agg["loss"] / n_upd, kl=agg["kl"] / (n_mb * n_upd),
                       clip_frac=agg["clip_frac"] / (n_mb * n_upd), grad_norm=gnorm,
                       n_trained=int(ids.size(0)), skipped=0, t_total=time.time() - t0)
        return metrics

    # ------------------------------------------------------------------ main loop
    def run_eval(self) -> dict:
        res = evaluate(self.model, self.tok, self.dev, n_samples=1, ks=(1,),
                       max_new_tokens=self.cfg.eval_max_new_tokens, max_prompt_len=self.cfg.max_prompt_len,
                       task=self.cfg.task)
        res["step"] = self.step   # per_problem_correct kept: lets scripts/compare.py pair two evals
        self._log("eval.jsonl", res)
        return res

    def train(self) -> None:
        cfg = self.cfg
        if self.step == 0 and self.dev and cfg.eval_every > 0:
            print("[eval] baseline", {k: v for k, v in self.run_eval().items() if k != "per_problem_correct"})
        while self.step < cfg.steps:
            m = self.train_step()
            self.step += 1
            m["step"] = self.step
            self._log("train.jsonl", m)
            # 4 significant figures, not 4 decimals: warmup lr (2e-6) used to print as 0.0
            print(json.dumps({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
            if self.dev and cfg.eval_every > 0 and self.step % cfg.eval_every == 0:
                print("[eval]", {k: v for k, v in self.run_eval().items() if k != "per_problem_correct"})
            if cfg.save_every > 0 and (self.step % cfg.save_every == 0 or self.step == cfg.steps):
                self.save()
