"""Paired comparison of two evaluations of the same problems.

Inputs are files written by `scripts/eval.py --out` (or lines of a run's eval.jsonl, which
now keep per-problem results). Pick an eval.jsonl line by step with FILE:step=N.

    python scripts/compare.py runs/base_test.json runs/R0_step50_test.json
    python scripts/compare.py runs/R0_s0/eval.jsonl:step=0 runs/R0_s0/eval.jsonl:step=50

With n_samples > 1 the per-problem score is the fraction of samples correct (pass@1 estimate).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from grpo.stats import compare  # noqa: E402


def load(spec: str) -> tuple[list[float], dict]:
    path, step = spec, None
    if ":step=" in spec:
        path, s = spec.rsplit(":step=", 1)
        step = int(s)
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    rows = [json.loads(l) for l in text.splitlines()] if path.endswith(".jsonl") else [json.loads(text)]
    if step is not None:
        rows = [r for r in rows if r.get("step") == step]
        if not rows:
            raise SystemExit(f"{path}: no eval at step {step}")
    row = rows[-1]
    if "per_problem_correct" not in row:
        raise SystemExit(f"{spec}: no per_problem_correct (evals logged before 3 Dec can't be paired; re-run eval.py --out)")
    n = row.get("n_samples", 1)
    return [c / n for c in row["per_problem_correct"]], row


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, ra = load(sys.argv[1])
    b, rb = load(sys.argv[2])
    res = compare(a, b)
    print(f"A: {sys.argv[1]}  acc {res['acc_a']:.3f}")
    print(f"B: {sys.argv[2]}  acc {res['acc_b']:.3f}")
    print(f"B - A = {100 * res['diff']:+.1f} points, 95% paired bootstrap CI [{100 * res['ci_low']:+.1f}, "
          f"{100 * res['ci_high']:+.1f}] over {res['n']} problems")
    if "p_value" in res:
        print(f"McNemar exact: B fixed {res['n01']}, broke {res['n10']}, p = {res['p_value']:.4f}")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
