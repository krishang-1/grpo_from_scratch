"""Evaluate merged / scaled / sparsified GRPO updates on the dev split.

The base model is loaded once; each configuration is applied as dense weight deltas
(grpo/merge.py) and the weights are restored before the next one.

Q1, alpha-scaling (dose response), with pass@k to test sharpening vs new capability:
    python scripts/merge_eval.py --mode scale --runs runs/R0_s0/checkpoint \
        --alphas 0,0.25,0.5,0.75,1,1.25,1.5,2 --n_samples 16 --ks 1,4,16
Q2, soup of two runs (also reports each run alone):
    python scripts/merge_eval.py --mode soup --runs runs/R0_s0/checkpoint,runs/R1_s0/checkpoint
Q3, DARE sparsity sweep:
    python scripts/merge_eval.py --mode dare --runs runs/R0_s0/checkpoint --ps 0,0.5,0.7,0.9,0.99
Q4, merging specialists (task arithmetic vs TIES):
    python scripts/merge_eval.py --mode ties --runs runs/A/checkpoint,runs/B/checkpoint --density 0.2 --lam 1.0

Every configuration appends one JSON line to --out (default runs/merge_results.jsonl).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from grpo import merge  # noqa: E402
from grpo.config import GRPOConfig  # noqa: E402
from grpo.tasks import get_task  # noqa: E402
from grpo.evaluate import evaluate  # noqa: E402
from grpo.trainer import load_policy  # noqa: E402


def floats(s):
    return [float(x) for x in s.split(",") if x != ""]


def configs(a, run_deltas):
    """Yield (name, params, deltas) for the requested mode."""
    names = [r.split("/")[-1].replace("@", "_") if r.startswith("hf://")
             else os.path.basename(os.path.dirname(os.path.normpath(r))) for r in a.runs.split(",")]
    if a.mode == "scale":
        for al in floats(a.alphas):
            yield f"{names[0]} x{al:g}", {"alpha": al}, merge.scale(run_deltas[0], al)
    elif a.mode == "soup":
        for n, d in zip(names, run_deltas):
            yield n, {"run": n}, d
        yield "soup(" + "+".join(names) + ")", {"weights": "uniform"}, merge.average(run_deltas)
    elif a.mode == "dare":
        for p in floats(a.ps):
            yield f"{names[0]} dare p={p:g}", {"p": p, "seed": a.seed}, merge.dare(run_deltas[0], p, a.seed)
    elif a.mode == "ties":
        for n, d in zip(names, run_deltas):
            yield n, {"run": n}, d
        yield "task_arith", {"lam": a.lam}, merge.add(run_deltas, a.lam)
        yield f"ties d={a.density:g}", {"density": a.density, "lam": a.lam}, merge.ties(run_deltas, a.density, a.lam)
        dared = [merge.dare(d, 1 - a.density, a.seed + i) for i, d in enumerate(run_deltas)]
        yield f"dare+ties d={a.density:g}", {"density": a.density, "lam": a.lam}, merge.ties(dared, 1.0, a.lam)
    else:
        raise ValueError(a.mode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["scale", "soup", "dare", "ties"], required=True)
    p.add_argument("--runs", required=True, help="comma-separated checkpoint/ folders or hf://<repo>[@step=N]")
    p.add_argument("--model_name", default=GRPOConfig.model_name)
    p.add_argument("--alphas", default="0,0.5,1,1.5,2")
    p.add_argument("--ps", default="0,0.5,0.9,0.99")
    p.add_argument("--density", type=float, default=0.2)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", default="gsm8k", help="which task to evaluate on: gsm8k | mbpp")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--n_samples", type=int, default=1, help="1 = greedy; >1 = sampled pass@k")
    p.add_argument("--ks", default="1")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--batch_prompts", type=int, default=16)
    p.add_argument("--out", default="runs/merge_results.jsonl")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_policy(GRPOConfig(model_name=a.model_name), device)
    model.eval()
    runs = a.runs.split(",")
    run_deltas = [merge.load_run_deltas(r) for r in runs]
    for r, d in zip(runs, run_deltas):
        print(f"[delta] {r}: {json.dumps(merge.delta_stats(d))}", flush=True)

    _, dev, test = get_task(a.task).load(GRPOConfig.dev_size)
    problems = dev if a.split == "dev" else test
    if a.limit:
        problems = problems[: a.limit]
    ks = tuple(int(k) for k in a.ks.split(","))

    patcher = merge.WeightPatcher(model)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for name, params, deltas in configs(a, run_deltas):
        t0 = time.time()
        patcher.apply(deltas)
        res = evaluate(model, tok, problems, n_samples=a.n_samples, ks=ks, temperature=a.temperature,
                       max_new_tokens=a.max_new_tokens, batch_prompts=a.batch_prompts, task=a.task)
        row = {"mode": a.mode, "config": name, **params, "task": a.task, "split": a.split,
               "n_samples": a.n_samples, "seconds": round(time.time() - t0, 1),
               **{k: v for k, v in res.items() if k != "per_problem_correct"},
               "delta_fro": merge.delta_stats(deltas)["fro_norm"], "runs": runs}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
    patcher.restore()


if __name__ == "__main__":
    main()
