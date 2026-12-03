"""One-screen summary of finished or in-progress runs.

    python scripts/summarize_runs.py runs/R0_s0 runs/R1_s0

Per run: steps done, dev accuracy at every eval, train reward / truncation / KL / zero-variance
groups averaged over the first and last 20 steps, mean step time. Plain text, safe to paste.
"""
import json
import os
import sys


def read(path):
    if not os.path.exists(path):
        return []
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def avg(rows, key):
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else float("nan")


def summarize(run_dir, window=20):
    tr = read(os.path.join(run_dir, "train.jsonl"))
    ev = read(os.path.join(run_dir, "eval.jsonl"))
    name = os.path.basename(os.path.normpath(run_dir))
    lines = [f"== {name}: {len(tr)} steps logged"]
    if ev:
        lines.append("   dev pass@1: " + "  ".join(f"step {r['step']}: {r['pass@1']:.3f}" for r in ev))
        lines.append("   dev mean completion tokens: " + "  ".join(f"{r['mean_completion_tokens']:.0f}" for r in ev))
    if tr:
        first, last = tr[:window], tr[-window:]
        for key in ("reward_mean", "frac_truncated", "completion_len", "kl", "frac_zero_var_groups", "grad_norm"):
            lines.append(f"   {key:22s} first {len(first):>3}: {avg(first, key):8.4f}   last {len(last):>3}: {avg(last, key):8.4f}")
        lines.append(f"   mean step time: {avg(tr, 't_total'):.1f} s (rollout {avg(tr, 't_rollout'):.1f} s)")
        skipped = sum(int(r.get("skipped", 0)) for r in tr)
        if skipped:
            lines.append(f"   skipped steps (all groups unanimous): {skipped}")
    return "\n".join(lines)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(summarize(d))
