"""Eval-path sanity check: write a checkpoint whose LoRA update is exactly zero (B = 0, as at init),
in the same format as a training run. Scoring it with scripts/eval.py must reproduce the base model
problem for problem; any difference is an artefact of the checkpoint/eval path, not of training.

Usage:
    python scripts/zero_lora_check.py --output_dir runs/ZERO --dtype fp16
    python scripts/eval.py --split test --dtype fp16 --checkpoint runs/ZERO/checkpoint --out runs/ZERO_test.json
    python scripts/eval.py --split test --dtype fp16 --out runs/base_test.json
    python scripts/compare.py runs/base_test.json runs/ZERO_test.json      # expect +0.0 points, 0 fixed / 0 broke
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from grpo.config import parse_config  # noqa: E402
from grpo.lora import inject_lora, lora_state_dict  # noqa: E402
from grpo.trainer import load_policy  # noqa: E402

if __name__ == "__main__":
    cfg = parse_config()
    model, _ = load_policy(cfg, torch.device("cpu"))
    inject_lora(model, cfg.lora_r, cfg.lora_alpha, 0.0)
    state = lora_state_dict(model)
    b = [k for k in state if "lora_B" in k]
    assert b and all(float(state[k].abs().max()) == 0.0 for k in b), "LoRA B must be zero at init"
    out = os.path.join(cfg.output_dir, "checkpoint")
    os.makedirs(out, exist_ok=True)
    torch.save(state, os.path.join(out, "lora.pt"))
    with open(os.path.join(cfg.output_dir, "config.json"), "w") as f:
        f.write(json.dumps({**json.loads(cfg.to_json()), "method": "zero_lora"}, indent=2))
    print(f"wrote zero-update checkpoint ({len(state)} LoRA tensors, {len(b)} B matrices all zero) to {out}")
