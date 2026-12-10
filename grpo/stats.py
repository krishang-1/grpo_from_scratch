"""Is model B really better than model A on the same problems?

Both models answer the SAME problems, so compare them problem by problem (paired),
not as two independent accuracies. Pairing removes the shared "this problem is hard"
variance, so a paired test is much more sensitive than eyeballing two numbers each
with its own +-3.5-point standard error.

  paired_bootstrap : 95% CI for accuracy(B) - accuracy(A), resampling problems
  mcnemar_exact    : exact two-sided p-value from the problems where the models disagree
"""
from __future__ import annotations

import math
import random


def _check(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty per-problem score lists (same problems, same order)")


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """a, b: per-problem scores in [0, 1] (0/1 correctness, or per-problem pass@k)."""
    _check(a, b)
    n = len(a)
    d = [y - x for x, y in zip(a, b)]
    mean = sum(d) / n
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {"n": n, "acc_a": sum(a) / n, "acc_b": sum(b) / n, "diff": mean, "ci_low": lo, "ci_high": hi,
            "frac_boot_le_0": sum(x <= 0 for x in boots) / n_boot}


def mcnemar_exact(a: list[int], b: list[int]) -> dict:
    """Exact McNemar test on 0/1 correctness. Only discordant problems carry information:
    n01 = A wrong & B right, n10 = A right & B wrong. Under H0 (equal accuracy) n01 ~ Bin(n01+n10, 1/2)."""
    _check(a, b)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    m = n01 + n10
    if m == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}
    k = min(n01, n10)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return {"n01": n01, "n10": n10, "p_value": min(1.0, 2 * tail)}


def compare(a: list[float], b: list[float], **kw) -> dict:
    out = paired_bootstrap(a, b, **kw)
    if all(x in (0, 1) for x in a) and all(y in (0, 1) for y in b):
        out.update(mcnemar_exact([int(x) for x in a], [int(y) for y in b]))
    return out
