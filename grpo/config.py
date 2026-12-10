from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class GRPOConfig:
    # model / data
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    task: str = "gsm8k"              # gsm8k | mbpp  (see grpo/tasks.py)
    dataset: str = ""                # "" = the task's default HF dataset
    dev_size: int = 200
    output_dir: str = "runs/default"
    seed: int = 0
    dtype: str = "auto"              # auto | fp16 | bf16 | fp32   (T4 has no bf16 -> auto picks fp16)

    # LoRA
    lora_r: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.0        # keep 0: dropout makes old/new log-probs disagree

    # rollout
    prompts_per_step: int = 8
    group_size: int = 8              # G
    max_new_tokens: int = 384
    max_prompt_len: int = 512
    temperature: float = 1.0
    top_p: float = 1.0

    # objective
    beta: float = 0.04               # KL weight; 0 disables the reference pass entirely
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.2       # DAPO "clip-higher" uses e.g. 0.28
    num_iterations: int = 1          # optimisation passes per rollout batch (mu)
    adv_scale: str = "std"           # std (GRPO) | none (Dr. GRPO)
    loss_agg: str = "token"          # token (DAPO) | seq (original GRPO)
    filter_zero_var: bool = False    # drop groups with identical rewards before the update
    overlong_buffer: int = 0         # >0: soft length penalty over the last N tokens before max_new_tokens (DAPO)
    overlong_factor: float = 1.0     # size of that penalty at the limit
    train_ids: str = ""              # optional JSON list of training-problem ids to keep (difficulty filter)
    format_bonus: float = 0.0
    fallback_last_number: bool = False

    # optimisation
    steps: int = 200
    lr: float = 2e-5
    warmup_steps: int = 10
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    micro_batch_size: int = 8
    grad_checkpointing: bool = True

    # bookkeeping
    eval_every: int = 25
    eval_problems: int = 200         # dev problems used for in-training greedy eval (<= dev_size)
    eval_max_new_tokens: int = 512
    save_every: int = 25
    log_samples: int = 2             # completions written to samples.jsonl per step
    hub_repo: str = ""               # optional HF repo to push checkpoints (resume across Kaggle sessions)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)


def _parse_bool(s: str) -> bool:
    if s.lower() in ("1", "true", "yes", "y"):
        return True
    if s.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {s!r}")


def parse_config(argv=None) -> GRPOConfig:
    p = argparse.ArgumentParser(description="GRPO from scratch")
    for f in dataclasses.fields(GRPOConfig):
        t = {"int": int, "float": float, "str": str, "bool": _parse_bool}[f.type if isinstance(f.type, str) else f.type.__name__]
        p.add_argument(f"--{f.name}", type=t, default=f.default)
    return GRPOConfig(**vars(p.parse_args(argv)))
