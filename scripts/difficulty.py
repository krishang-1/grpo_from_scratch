"""Score every GSM8K training problem by how often the *base* model solves it, then write the ids
of the problems in a pass-rate band, for --train_ids. Problems the model always solves or never
solves give all-equal rewards in a GRPO group, so they carry no learning signal.

    python scripts/difficulty.py --n_samples 8 --lo 0.1 --hi 0.9 --out runs/train_ids_10_90.json
    python scripts/difficulty.py --shard 0 --n_shards 2 ...   # split across GPUs, then --merge
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from grpo.config import GRPOConfig  # noqa: E402
from grpo.data import load_gsm8k, problem_id  # noqa: E402
from grpo.evaluate import evaluate  # noqa: E402
from grpo.trainer import load_policy  # noqa: E402


def band(rates: dict, lo: float, hi: float) -> list[str]:
    return sorted(k for k, r in rates.items() if lo <= r <= hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--batch_prompts", type=int, default=16)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--lo", type=float, default=0.1)
    p.add_argument("--hi", type=float, default=0.9)
    p.add_argument("--rates_out", default="runs/train_pass_rates.json")
    p.add_argument("--merge", nargs="*", default=None, help="merge shard rate files instead of scoring")
    p.add_argument("--out", default="runs/train_ids.json")
    a = p.parse_args()

    if a.merge is not None:
        rates = {}
        for f in a.merge:
            rates.update(json.load(open(f)))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tok = load_policy(GRPOConfig(dtype=a.dtype), device)
        train, _, _ = load_gsm8k(GRPOConfig.dev_size)
        probs = train[a.shard::a.n_shards]
        res = evaluate(model, tok, probs, n_samples=a.n_samples, ks=(1,), temperature=a.temperature,
                       max_new_tokens=a.max_new_tokens, batch_prompts=a.batch_prompts)
        rates = {problem_id(q["question"]): c / a.n_samples for q, c in zip(probs, res["per_problem_correct"])}
        os.makedirs(os.path.dirname(a.rates_out) or ".", exist_ok=True)
        json.dump(rates, open(a.rates_out, "w"))
    ids = band(rates, a.lo, a.hi)
    hist = {f"{b / 8:.3f}": sum(1 for r in rates.values() if abs(r - b / 8) < 1e-9) for b in range(9)}
    print(json.dumps({"problems": len(rates), "kept": len(ids), "band": [a.lo, a.hi], "pass_rate_hist": hist}))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(ids, open(a.out, "w"))


if __name__ == "__main__":
    main()
