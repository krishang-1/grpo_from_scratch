"""Tasks with verifiable rewards. A task supplies data, prompts and a scorer; the trainer,
evaluation and merging code are task-agnostic.

  gsm8k : grade-school math; reward = last \\boxed{} equals the gold number (grpo/rewards.py)
  mbpp  : Python functions; reward = the code passes every unit test (grpo/code_exec.py)

Problems are dicts with "question" (the prompt text) and "gold" (whatever the scorer needs).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from . import code_exec
from .data import SYSTEM_PROMPT as GSM8K_SYSTEM
from .data import load_gsm8k
from .rewards import is_correct

MBPP_SYSTEM = ("You are an expert Python programmer. Write a correct, self-contained Python function "
               "for the task. Put the complete code in a single ```python code block.")


@dataclass(frozen=True)
class Task:
    name: str
    system_prompt: str
    load: Callable[..., tuple[list[dict], list[dict], list[dict]]]
    score: Callable[[str, object], bool]          # (completion text, problem["gold"]) -> correct?
    batch_score: Callable[[list[str], list[object]], list[bool]] | None = None

    def messages(self, problem_or_question) -> list[dict]:
        q = problem_or_question["question"] if isinstance(problem_or_question, dict) else problem_or_question
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": q}]

    def rewards(self, texts: list[str], golds: list[object]) -> list[float]:
        if self.batch_score is not None:
            return [float(x) for x in self.batch_score(texts, golds)]
        return [float(self.score(t, g)) for t, g in zip(texts, golds)]


# ---------------------------------------------------------------- MBPP
def mbpp_problem(row: dict) -> dict:
    """Show ONE test in the prompt (it fixes the function name and signature) but grade on ALL
    tests, plus the harder challenge tests when the row has them. Showing every graded test
    would let the policy pass by hard-coding the expected outputs: classic reward hacking."""
    tests = list(row["test_list"]) + list(row.get("challenge_test_list") or [])
    question = (f"{row['text']}\n\nYour function must satisfy tests like this one:\n"
                f"{row['test_list'][0]}")
    return {"question": question,
            "gold": {"tests": tests, "setup": row.get("test_setup_code") or "", "task_id": row.get("task_id")},
            "solution": f"```python\n{row['code'].strip()}\n```"}


def load_mbpp(dev_size: int = 0, split_seed: int = 1234, name: str = "google-research-datasets/mbpp"):
    """train = MBPP train (374); dev = MBPP validation (90); test = MBPP test (500). dev_size, if
    set, trims dev to that many problems (fixed seed) for faster in-training evals."""
    from datasets import load_dataset

    ds = load_dataset(name, "full")
    train = [mbpp_problem(r) for r in ds["train"]]
    dev = [mbpp_problem(r) for r in ds["validation"]]
    test = [mbpp_problem(r) for r in ds["test"]]
    if dev_size and dev_size < len(dev):
        idx = list(range(len(dev)))
        random.Random(split_seed).shuffle(idx)
        dev = [dev[i] for i in sorted(idx[:dev_size])]
    return train, dev, test


def mbpp_score(text: str, gold: dict) -> bool:
    code = code_exec.extract_code(text)
    return code is not None and code_exec.run_tests(code, gold["tests"], gold["setup"])


def mbpp_batch(texts: list[str], golds: list[dict]) -> list[bool]:
    return code_exec.score_many([code_exec.extract_code(t) for t in texts],
                                [g["tests"] for g in golds], [g["setup"] for g in golds])


TASKS: dict[str, Task] = {
    "gsm8k": Task("gsm8k", GSM8K_SYSTEM, load_gsm8k, lambda text, gold: is_correct(text, gold)),
    "mbpp": Task("mbpp", MBPP_SYSTEM, load_mbpp, mbpp_score, mbpp_batch),
}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    return TASKS[name]
