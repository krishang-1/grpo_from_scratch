"""Majority vote over 16 samples (self-consistency) on the GSM8K test set, base model.
Usage: python scripts/maj_vote.py SHARD NSHARDS OUT.json"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sys, json, collections, torch
from grpo.config import GRPOConfig
from grpo.trainer import load_policy
from grpo.data import load_gsm8k, to_messages
from grpo.policy import generate_rollouts
from grpo.rewards import extract_answer, to_number
shard, nsh, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
N = 16
cfg = GRPOConfig(dtype="fp16")
model, tok = load_policy(cfg, torch.device("cuda"))
model.eval()
_, _, test = load_gsm8k(cfg.dev_size)
probs = test[shard::nsh]
rows = []
with torch.no_grad():
    for i in range(0, len(probs), 8):
        ch = probs[i:i + 8]
        roll = generate_rollouts(model, tok, [to_messages(p["question"]) for p in ch], group_size=N,
                                 max_new_tokens=512, temperature=0.8, do_sample=True)
        for j, p in enumerate(ch):
            gold = to_number(p["gold"])
            ans = [to_number(extract_answer(t)) for t in roll.texts[j * N:(j + 1) * N]]
            votes = collections.Counter(a for a in ans if a is not None)
            maj = votes.most_common(1)[0][0] if votes else None
            rows.append({"maj": int(maj is not None and maj == gold), "n_correct": sum(a == gold for a in ans),
                         "first": int(ans[0] == gold)})
json.dump(rows, open(out, "w"))
print(out, "maj@16", sum(r["maj"] for r in rows) / len(rows), "n", len(rows), flush=True)
