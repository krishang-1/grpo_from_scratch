"""Overlong length penalty and the difficulty (train_ids) filter."""
import json

import pytest

from grpo.data import problem_id
from grpo.rewards import overlong_penalty
from grpo.trainer import Trainer
from test_trainer import _cfg, _rand_reward


def test_overlong_penalty_ramp():
    pen = overlong_penalty([100, 384, 400, 448, 512, 600], max_len=512, buffer=128, factor=1.0)
    assert pen[:2] == [0.0, 0.0]                      # at or below max_len - buffer: no penalty
    assert pen[2] == pytest.approx(-16 / 128)
    assert pen[3] == pytest.approx(-0.5)              # halfway into the buffer
    assert pen[4] == -1.0 and pen[5] == -1.0          # at / past the limit (truncated)


def test_overlong_penalty_off_and_scaled():
    assert overlong_penalty([10, 999], 512, 0) == [0.0, 0.0]
    assert overlong_penalty([512], 512, 64, factor=0.5) == [-0.5]


def test_problem_id_is_stable_and_whitespace_insensitive():
    a = problem_id("Tom has 3 apples.")
    assert a == problem_id("  Tom has 3 apples.\n") and len(a) == 12
    assert a != problem_id("Tom has 4 apples.")


def test_trainer_logs_penalty_and_keeps_task_reward(tmp_path, tiny_tok, toy_problems):
    from conftest import _build_model
    cfg = _cfg(tmp_path, steps=2, max_new_tokens=12, overlong_buffer=4)
    tr = Trainer(cfg, _build_model(tiny_tok), tiny_tok, toy_problems, reward_fn=lambda t, g, i: [1.0] * len(t))
    tr.train()
    rows = [json.loads(l) for l in open(tmp_path / "run" / "train.jsonl")]
    assert all("overlong_pen" in r and r["overlong_pen"] <= 0 for r in rows)
    assert all(r["reward_mean"] == 1.0 for r in rows)   # reward_mean stays the task reward


def test_train_ids_filters_problems(tmp_path, tiny_tok, toy_problems):
    from conftest import _build_model
    keep = [problem_id(p["question"]) for p in toy_problems[:2]]
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(keep))
    tr = Trainer(_cfg(tmp_path, train_ids=str(ids)), _build_model(tiny_tok), tiny_tok, toy_problems,
                 reward_fn=_rand_reward)
    assert len(tr.sampler.problems) == 2
    ids.write_text(json.dumps(["nomatch"]))
    with pytest.raises(ValueError):
        Trainer(_cfg(tmp_path / "b", train_ids=str(ids)), _build_model(tiny_tok), tiny_tok, toy_problems,
                reward_fn=_rand_reward)


def test_difficulty_band():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("difficulty", os.path.join("scripts", "difficulty.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rates = {"a": 0.0, "b": 0.125, "c": 0.5, "d": 0.875, "e": 1.0}
    assert mod.band(rates, 0.1, 0.9) == ["b", "c", "d"]
