"""Rejection-sampling data: sample the base model on GSM8K train problems, keep correct, untruncated
solutions (up to 2 distinct per problem). Usage: python scripts/rft_gen.py SHARD NSHARDS OUT.json"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import json
import torch
from grpo.config import GRPOConfig
from grpo.trainer import load_policy
from grpo.data import load_gsm8k, to_messages
from grpo.policy import generate_rollouts
from grpo.rewards import extract_answer, to_number
shard, nsh, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
NTRAIN, N = 2400, 4
cfg = GRPOConfig(dtype="fp16")
model, tok = load_policy(cfg, torch.device("cuda"))
model.eval()
train, _, _ = load_gsm8k(cfg.dev_size)
idx = list(range(min(NTRAIN, len(train))))[shard::nsh]
rows, n_samples, n_correct = [], 0, 0
with torch.no_grad():
    for i in range(0, len(idx), 8):
        ch = idx[i:i + 8]
        roll = generate_rollouts(model, tok, [to_messages(train[k]["question"]) for k in ch], group_size=N,
                                 max_new_tokens=512, temperature=0.8, do_sample=True)
        for j, k in enumerate(ch):
            gold, seen = to_number(train[k]["gold"]), set()
            for r in range(j * N, (j + 1) * N):
                n_samples += 1
                t = roll.texts[r].strip()
                if bool(roll.truncated[r]) or to_number(extract_answer(t)) != gold:
                    continue
                n_correct += 1
                if t in seen or len(seen) >= 2:
                    continue
                seen.add(t)
                rows.append({"k": k, "question": train[k]["question"], "gold": train[k]["gold"], "solution": t})
json.dump(rows, open(out, "w"))
print(out, "samples", n_samples, "correct", n_correct, "kept", len(rows), "problems", len({r["k"] for r in rows}), flush=True)
