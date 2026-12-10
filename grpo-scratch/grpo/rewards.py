"""Verifiable rewards for GSM8K.

The reward is deliberately strict and binary by default: 1.0 if the last
\\boxed{...} in the completion equals the gold answer numerically, else 0.0.
No partial credit and no format bonus unless you turn them on, so that any
gain in reward is a gain in correctness, not in formatting.
"""
from __future__ import annotations

import re
from fractions import Fraction

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def last_boxed(text: str) -> str | None:
    """Return the contents of the last \\boxed{...}, handling nested braces."""
    start = text.rfind("\\boxed")
    if start == -1:
        return None
    i = text.find("{", start)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None  # unbalanced: model got truncated mid-answer


def last_number(text: str) -> str | None:
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def to_number(s: str | None) -> Fraction | None:
    """Parse a GSM8K-style answer string into an exact Fraction, or None."""
    if s is None:
        return None
    s = s.strip()
    # strip common LaTeX / unit wrappers
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|mbox|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\!", "").replace("\\,", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    frac = re.fullmatch(r"(-?)\\d?frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if frac:
        sign = -1 if frac.group(1) else 1
        den = int(frac.group(3))
        return None if den == 0 else sign * Fraction(int(frac.group(2)), den)
    simple = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if simple:
        den = int(simple.group(2))
        return None if den == 0 else Fraction(int(simple.group(1)), den)
    m = re.fullmatch(r"-?\d+(?:\.\d+)?|-?\.\d+", s)
    if m:
        return Fraction(s)
    # last resort: a single number embedded in units, e.g. "18 dollars"
    nums = _NUM_RE.findall(s)
    if len(nums) == 1:
        return Fraction(nums[0].replace(",", ""))
    return None


def parse_gold(gsm8k_answer_field: str) -> str:
    """GSM8K gold answers end with '#### <number>'."""
    return gsm8k_answer_field.split("####")[-1].strip().replace(",", "")


def extract_answer(completion: str, fallback_last_number: bool = False) -> str | None:
    ans = last_boxed(completion)
    if ans is None and fallback_last_number:
        ans = last_number(completion)
    return ans


def is_correct(completion: str, gold: str, fallback_last_number: bool = False) -> bool:
    pred = to_number(extract_answer(completion, fallback_last_number))
    ref = to_number(gold)
    return pred is not None and ref is not None and pred == ref


def gsm8k_reward(
    texts: list[str],
    golds: list[str],
    completion_ids=None,
    *,
    fallback_last_number: bool = False,
    format_bonus: float = 0.0,
) -> list[float]:
    """Batch reward function with the signature the trainer expects."""
    out = []
    for t, g in zip(texts, golds):
        r = 1.0 if is_correct(t, g, fallback_last_number) else 0.0
        if format_bonus and last_boxed(t) is not None:
            r += format_bonus
        out.append(r)
    return out


def overlong_penalty(lengths, max_len: int, buffer: int, factor: float = 1.0) -> list[float]:
    """DAPO-style soft overlong punishment (<= 0), added to the task reward.

    0 for completions up to max_len - buffer tokens, then a linear ramp to -factor at max_len,
    and -factor for a completion that hit the limit. buffer=0 disables it. A truncated answer
    already scores 0 on correctness; the ramp warns the policy *before* it gets there, which is
    the failure that collapsed the no-KL seed-1 run (lengths 290 -> 402, truncation 5% -> 21%).
    """
    if buffer <= 0:
        return [0.0] * len(lengths)
    start = max_len - buffer
    out = []
    for n in lengths:
        n = int(n)
        if n <= start:
            out.append(0.0)
        elif n >= max_len:
            out.append(-factor)
        else:
            out.append(-factor * (n - start) / buffer)
    return out
