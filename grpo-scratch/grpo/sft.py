"""Supervised fine-tuning baseline: same model, same hand-written LoRA, same prompts, but trained
to imitate the reference solutions with plain next-token cross-entropy.

Why it exists:
  * the obvious interview question, "why RL instead of just fine-tuning on the answers?", needs a
    measured answer: GRPO vs SFT at a matched budget, on the same dev/test problems;
  * Q4 of the merging study compares how RL updates and SFT updates interfere when merged.

Checkpoints are written in the same format as GRPO runs (checkpoint/lora.pt + config.json), so
scripts/eval.py, scripts/merge_eval.py and scripts/compare.py work on them unchanged.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .config import GRPOConfig
from .data import PromptSampler
from .evaluate import evaluate
from .lora import lora_parameters, lora_state_dict
from .tasks import get_task
from .trainer import load_policy, prepare_model, set_seed


def build_example(tokenizer, messages: list[dict], target: str, max_len: int) -> tuple[list[int], list[int]]:
    """Token ids for prompt + target + EOS, and labels that are -100 on the prompt (no loss there)."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    return ids, labels


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int, device) -> dict:
    """Right-pad to the longest example; padding is masked out of attention and loss."""
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    for r, (i, l) in enumerate(batch):
        ids[r, :len(i)] = torch.tensor(i)
        labels[r, :len(l)] = torch.tensor(l)
        attn[r, :len(i)] = 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": attn.to(device)}


def masked_ce(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Sum of next-token cross-entropy over labelled positions, and how many there were."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    loss = torch.nn.functional.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                                             shift_labels.reshape(-1), ignore_index=-100, reduction="sum")
    return loss, int((shift_labels != -100).sum().item())


class SFTTrainer:
    def __init__(self, cfg: GRPOConfig, model=None, tokenizer=None, train_problems=None, dev_problems=None,
                 device=None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(cfg.seed)
        if model is None:
            model, tokenizer = load_policy(cfg, self.device)
        self.model, self.tok = model, tokenizer
        self.device = next(self.model.parameters()).device
        prepare_model(self.model, cfg)
        self.task = get_task(cfg.task)
        if train_problems is None:
            kw = {"name": cfg.dataset} if cfg.dataset else {}
            train_problems, dev_problems, _ = self.task.load(cfg.dev_size, **kw)
        missing = [p for p in train_problems if "solution" not in p]
        if missing:
            raise ValueError(f"{len(missing)} training problems have no reference 'solution'")
        self.dev = (dev_problems or [])[: cfg.eval_problems]
        self.sampler = PromptSampler(train_problems, cfg.seed)
        self.params = lora_parameters(self.model)
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        warm = max(cfg.warmup_steps, 1)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / warm))
        dtype = next(self.model.parameters()).dtype
        self.use_amp = self.device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
        self.amp_dtype = dtype
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and dtype == torch.float16)
        self.out = Path(cfg.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps({**json.loads(cfg.to_json()), "method": "sft"}, indent=2))
        self.step = 0

    def _autocast(self):
        if self.use_amp:
            return torch.autocast("cuda", dtype=self.amp_dtype)
        return torch.autocast("cpu", enabled=False)

    def train_step(self) -> dict:
        cfg = self.cfg
        t0 = time.time()
        problems = self.sampler.next(cfg.prompts_per_step)
        examples = [build_example(self.tok, self.task.messages(p), p["solution"], cfg.max_prompt_len + cfg.max_new_tokens)
                    for p in problems]
        n_tok = sum(sum(1 for x in l[1:] if x != -100) for _, l in examples)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(0, len(examples), cfg.micro_batch_size):
            batch = collate(examples[i:i + cfg.micro_batch_size], self.tok.pad_token_id, self.device)
            with self._autocast():
                logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                    use_cache=False).logits
            loss_sum, _ = masked_ce(logits, batch["labels"])
            loss = loss_sum / max(n_tok, 1)            # mean over every target token in the whole batch
            self.scaler.scale(loss).backward()
            total += loss.item()
        self.scaler.unscale_(self.opt)
        gnorm = torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm).item()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        return {"loss": total, "grad_norm": gnorm, "target_tokens": n_tok, "lr": self.sched.get_last_lr()[0],
                "t_total": time.time() - t0}

    def save(self) -> None:
        d = self.out / "checkpoint"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(lora_state_dict(self.model), d / "lora.pt")

    def run_eval(self) -> dict:
        res = evaluate(self.model, self.tok, self.dev, n_samples=1, ks=(1,),
                       max_new_tokens=self.cfg.eval_max_new_tokens, max_prompt_len=self.cfg.max_prompt_len,
                       task=self.cfg.task)
        res["step"] = self.step
        with open(self.out / "eval.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        return res

    def train(self) -> None:
        cfg = self.cfg
        if self.dev and cfg.eval_every > 0:
            print("[eval] baseline", {k: v for k, v in self.run_eval().items() if k != "per_problem_correct"})
        while self.step < cfg.steps:
            m = self.train_step()
            self.step += 1
            m["step"] = self.step
            with open(self.out / "train.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(m) + "\n")
            print(json.dumps({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
            if self.dev and cfg.eval_every > 0 and self.step % cfg.eval_every == 0:
                print("[eval]", {k: v for k, v in self.run_eval().items() if k != "per_problem_correct"})
            if cfg.save_every > 0 and (self.step % cfg.save_every == 0 or self.step == cfg.steps):
                self.save()
