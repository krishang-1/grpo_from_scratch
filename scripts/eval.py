"""Evaluate the base model or a trained LoRA checkpoint.

Greedy pass@1 on the dev split:
    python scripts/eval.py --split dev
pass@k curve (sharpening vs new capability), sampled at T=1:
    python scripts/eval.py --split dev --n_samples 64 --ks 1,4,16,64
A trained checkpoint:
    python scripts/eval.py --split test --checkpoint runs/g8_kl004/checkpoint
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from grpo.config import GRPOConfig  # noqa: E402
from grpo.tasks import get_task  # noqa: E402
from grpo.evaluate import evaluate  # noqa: E402
from grpo.hub import resolve_checkpoint  # noqa: E402
from grpo.lora import inject_lora, load_lora_state_dict  # noqa: E402
from grpo.trainer import load_policy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default=GRPOConfig.model_name)
    p.add_argument("--task", default="", help="gsm8k | mbpp (default: the checkpoint's task, else gsm8k)")
    p.add_argument("--checkpoint", default="", help="a run's checkpoint/ folder, or hf://<repo>[@step=N|@rev=X]")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N problems")
    p.add_argument("--n_samples", type=int, default=1)
    p.add_argument("--ks", default="1")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--dtype", default="", help="override the run's dtype (fp16 on T4)")
    p.add_argument("--batch_prompts", type=int, default=16)
    p.add_argument("--out", default="")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = a.checkpoint
    if a.checkpoint:
        a.checkpoint = resolve_checkpoint(a.checkpoint)
    cfg = GRPOConfig(model_name=a.model_name, task=a.task or "gsm8k")
    if a.checkpoint:
        saved = os.path.join(a.checkpoint, "..", "config.json")
        if os.path.exists(saved):
            saved_cfg = json.load(open(saved))
            saved_cfg.setdefault("task", "gsm8k")
            if saved_cfg.get("dataset") == "openai/gsm8k":   # configs written before tasks existed
                saved_cfg["dataset"] = ""
            known = set(GRPOConfig.__dataclass_fields__)
            cfg = GRPOConfig(**{k: v for k, v in saved_cfg.items() if k in known})
            if a.task:
                cfg.task = a.task
    if a.dtype:
        cfg.dtype = a.dtype
    model, tok = load_policy(cfg, device)
    if a.checkpoint:
        inject_lora(model, cfg.lora_r, cfg.lora_alpha, 0.0)
        load_lora_state_dict(model, torch.load(os.path.join(a.checkpoint, "lora.pt"), map_location=device))

    kw = {"name": cfg.dataset} if cfg.dataset else {}
    _, dev, test = get_task(cfg.task).load(cfg.dev_size, **kw)
    problems = dev if a.split == "dev" else test
    if a.limit:
        problems = problems[: a.limit]
    ks = tuple(int(k) for k in a.ks.split(","))
    res = evaluate(model, tok, problems, n_samples=a.n_samples, ks=ks, temperature=a.temperature,
                   max_new_tokens=a.max_new_tokens, batch_prompts=a.batch_prompts, task=cfg.task)
    res.update(split=a.split, task=cfg.task, checkpoint=spec or "base", model=cfg.model_name)
    print(json.dumps({k: v for k, v in res.items() if k != "per_problem_correct"}, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
