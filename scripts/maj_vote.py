"""Majority vote over N samples (self-consistency) on the GSM8K test set, for the base model or a checkpoint.

Shard across GPUs, then merge the JSON files:
    CUDA_VISIBLE_DEVICES=0 python scripts/maj_vote.py --shard 0 --nshards 2 --out runs/maj_0.json &
    CUDA_VISIBLE_DEVICES=1 python scripts/maj_vote.py --shard 1 --nshards 2 --out runs/maj_1.json
A trained run, any model size:
    python scripts/maj_vote.py --model_name Qwen/Qwen2.5-1.5B-Instruct \
        --checkpoint hf://krishang-raju/grpo-S15_s0 --out runs/maj_S15_s0.json
Old positional form still works:  python scripts/maj_vote.py SHARD NSHARDS OUT.json
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from grpo.config import GRPOConfig  # noqa: E402
from grpo.data import load_gsm8k, to_messages  # noqa: E402
from grpo.hub import resolve_checkpoint  # noqa: E402
from grpo.lora import inject_lora, load_lora_state_dict  # noqa: E402
from grpo.policy import generate_rollouts  # noqa: E402
from grpo.rewards import extract_answer, to_number  # noqa: E402
from grpo.trainer import load_policy  # noqa: E402


def parse(argv):
    if len(argv) == 3 and not argv[0].startswith("-"):          # legacy: SHARD NSHARDS OUT
        argv = ["--shard", argv[0], "--nshards", argv[1], "--out", argv[2]]
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default=GRPOConfig.model_name)
    p.add_argument("--checkpoint", default="", help="a run's checkpoint/ folder, or hf://<repo>[@step=N]")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--n", type=int, default=16, help="samples per problem")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--batch_prompts", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dtype", default="fp16")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    cfg = GRPOConfig(model_name=a.model_name, dtype=a.dtype)
    ckpt = resolve_checkpoint(a.checkpoint) if a.checkpoint else ""
    if ckpt:
        saved = os.path.join(ckpt, "..", "config.json")
        if os.path.exists(saved):
            s = json.load(open(saved))
            cfg = GRPOConfig(**{k: v for k, v in s.items() if k in GRPOConfig.__dataclass_fields__})
            cfg.dtype = a.dtype
    model, tok = load_policy(cfg, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if ckpt:
        inject_lora(model, cfg.lora_r, cfg.lora_alpha, 0.0)
        load_lora_state_dict(model, torch.load(os.path.join(ckpt, "lora.pt"), map_location=model.device))
    model.eval()
    _, _, test = load_gsm8k(cfg.dev_size)
    if a.limit:
        test = test[: a.limit]
    probs = test[a.shard::a.nshards]
    N, rows = a.n, []
    with torch.no_grad():
        for i in range(0, len(probs), a.batch_prompts):
            ch = probs[i:i + a.batch_prompts]
            roll = generate_rollouts(model, tok, [to_messages(p["question"]) for p in ch], group_size=N,
                                     max_new_tokens=a.max_new_tokens, temperature=a.temperature, do_sample=True)
            for j, p in enumerate(ch):
                gold = to_number(p["gold"])
                ans = [to_number(extract_answer(t)) for t in roll.texts[j * N:(j + 1) * N]]
                votes = collections.Counter(x for x in ans if x is not None)
                maj = votes.most_common(1)[0][0] if votes else None
                rows.append({"maj": int(maj is not None and maj == gold), "n_correct": sum(x == gold for x in ans),
                             "first": int(ans[0] == gold)})
    json.dump(rows, open(a.out, "w"))
    n = max(len(rows), 1)
    print(a.out, f"maj@{N}", sum(r["maj"] for r in rows) / n, "single", sum(r["first"] for r in rows) / n,
          f"pass@{N}", sum(r["n_correct"] > 0 for r in rows) / n, "n", len(rows), "model", cfg.model_name,
          "checkpoint", a.checkpoint or "base", flush=True)


if __name__ == "__main__":
    main()
