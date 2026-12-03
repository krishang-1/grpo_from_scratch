"""GSM8K loading and prompt formatting.

Splits (fixed for the whole project, so every run is comparable):
  train : GSM8K train minus a held-out dev slice  (~7.3k problems)
  dev   : `dev_size` problems carved from GSM8K train with a fixed seed;
          used for checkpoint selection and ablation decisions
  test  : GSM8K test (1,319) -- touched only for final numbers
"""
from __future__ import annotations

import random

from .rewards import parse_gold

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def to_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def _rows(ds) -> list[dict]:
    return [{"question": r["question"], "gold": parse_gold(r["answer"])} for r in ds]


def load_gsm8k(dev_size: int = 200, split_seed: int = 1234, name: str = "openai/gsm8k"):
    from datasets import load_dataset

    ds = load_dataset(name, "main")
    train = _rows(ds["train"])
    test = _rows(ds["test"])
    idx = list(range(len(train)))
    random.Random(split_seed).shuffle(idx)
    dev_idx = set(idx[:dev_size])
    dev = [train[i] for i in sorted(dev_idx)]
    train = [train[i] for i in range(len(train)) if i not in dev_idx]
    return train, dev, test


class PromptSampler:
    """Shuffled, epoch-based, resumable iterator over problems."""

    def __init__(self, problems: list[dict], seed: int):
        self.problems, self.seed = problems, seed
        self.epoch, self.cursor = 0, 0
        self._order = self._make_order()

    def _make_order(self):
        order = list(range(len(self.problems)))
        random.Random(self.seed + self.epoch).shuffle(order)
        return order

    def next(self, n: int) -> list[dict]:
        batch = []
        while len(batch) < n:
            if self.cursor >= len(self._order):
                self.epoch, self.cursor = self.epoch + 1, 0
                self._order = self._make_order()
            batch.append(self.problems[self._order[self.cursor]])
            self.cursor += 1
        return batch

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, s):
        self.epoch, self.cursor = s["epoch"], s["cursor"]
        self._order = self._make_order()
