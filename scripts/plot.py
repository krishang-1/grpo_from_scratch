"""Plot training curves for one or more runs.
    python scripts/plot.py runs/A_g8_kl004 runs/B_g8_kl0 --out plots/compare.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = [("reward_mean", "train reward (mean)"), ("completion_len", "completion length (tokens)"),
          ("frac_zero_var_groups", "zero-variance groups"), ("kl", "KL to base (k3)")]


def read(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def smooth(xs, w=10):
    out, acc = [], []
    for x in xs:
        acc.append(x)
        acc = acc[-w:]
        out.append(sum(acc) / len(acc))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="plots/curves.png")
    p.add_argument("--smooth", type=int, default=10)
    a = p.parse_args()
    fig, axes = plt.subplots(1, len(PANELS) + 1, figsize=(4.2 * (len(PANELS) + 1), 3.4))
    for run in a.runs:
        name = os.path.basename(os.path.normpath(run))
        tr = read(os.path.join(run, "train.jsonl"))
        ev = read(os.path.join(run, "eval.jsonl"))
        for ax, (key, title) in zip(axes, PANELS):
            pts = [(r["step"], r[key]) for r in tr if key in r]
            if pts:
                ax.plot([s for s, _ in pts], smooth([v for _, v in pts], a.smooth), label=name)
            ax.set_title(title)
            ax.set_xlabel("step")
        if ev:
            axes[-1].plot([r["step"] for r in ev], [r["pass@1"] for r in ev], marker="o", label=name)
        axes[-1].set_title("dev accuracy (greedy pass@1)")
        axes[-1].set_xlabel("step")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
