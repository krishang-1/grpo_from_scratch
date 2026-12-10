"""The MBPP task: code extraction, the test runner's failure modes, anti-hardcoding prompts,
and that the trainer runs end to end on a non-math task."""
import json

import pytest

from grpo import code_exec
from grpo.tasks import get_task, mbpp_problem

ROW = {
    "task_id": 2,
    "text": "Write a function to find the shared elements from the given two lists.",
    "code": "def similar_elements(a, b):\n    return tuple(set(a) & set(b))",
    "test_list": [
        "assert set(similar_elements((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))",
        "assert set(similar_elements((1, 2, 3, 4), (5, 4, 3, 7))) == set((3, 4))",
        "assert set(similar_elements((11, 12, 14, 13), (17, 15, 14, 13))) == set((13, 14))",
    ],
    "test_setup_code": "",
    "challenge_test_list": [],
}
GOOD = "Here you go:\n```python\ndef similar_elements(a, b):\n    return tuple(set(a) & set(b))\n```"


def test_extract_code_takes_last_block():
    assert code_exec.extract_code("x\n```python\nA = 1\n```\nthen\n```python\nB = 2\n```") == "B = 2"
    assert code_exec.extract_code("```\nC = 3\n```") == "C = 3"
    assert code_exec.extract_code("def f(): pass") is None          # no fence -> no credit


def test_runner_pass_fail_error_timeout():
    t = ["assert f(2) == 4"]
    assert code_exec.run_tests("def f(x):\n    return x * 2", t)
    assert not code_exec.run_tests("def f(x):\n    return x + 3", t)        # wrong answer
    assert not code_exec.run_tests("def f(x) return x", t)                  # syntax error
    assert not code_exec.run_tests("def f(x):\n    while True: pass", t, timeout=1.0)   # infinite loop
    assert code_exec.run_tests("def g(x):\n    return x", ["assert g(1) == 1"], setup="import math")


def test_early_exit_cannot_fake_a_pass():
    """Reward-hacking regression: exiting cleanly before the asserts must not count as passing."""
    t = ["assert f(2) == 999"]
    assert not code_exec.run_tests("import sys\ndef f(x):\n    return 0\nsys.exit(0)", t)
    assert not code_exec.run_tests("import os\ndef f(x):\n    return 0\nos._exit(0)", t)
    assert not code_exec.run_tests("def f(x):\n    return 0\nraise SystemExit", t)


def test_mbpp_prompt_shows_one_test_but_grades_all():
    p = mbpp_problem(ROW)
    assert ROW["test_list"][0] in p["question"]
    assert ROW["test_list"][1] not in p["question"] and ROW["test_list"][2] not in p["question"]
    assert p["gold"]["tests"] == ROW["test_list"]
    hardcoded = "```python\ndef similar_elements(a, b):\n    return (4, 5)\n```"   # passes only the shown test
    task = get_task("mbpp")
    assert task.score(GOOD, p["gold"]) and not task.score(hardcoded, p["gold"])


def test_mbpp_batch_rewards_and_messages():
    task = get_task("mbpp")
    p = mbpp_problem(ROW)
    assert task.rewards([GOOD, "no code here", GOOD.replace("&", "|")], [p["gold"]] * 3) == [1.0, 0.0, 0.0]
    msgs = task.messages(p)
    assert msgs[0]["role"] == "system" and "```python" in msgs[0]["content"] and msgs[1]["content"] == p["question"]


def test_gsm8k_task_matches_old_behaviour():
    task = get_task("gsm8k")
    assert task.rewards(["so \\boxed{72}", "72"], ["72", "72"]) == [1.0, 0.0]
    with pytest.raises(ValueError):
        get_task("chess")


def test_trainer_runs_on_mbpp(tmp_path, tiny_tok):
    from conftest import _build_model
    from grpo.config import GRPOConfig
    from grpo.trainer import Trainer
    probs = [mbpp_problem(ROW), mbpp_problem({**ROW, "text": "Same task, second copy."})]
    cfg = GRPOConfig(task="mbpp", output_dir=str(tmp_path / "run"), steps=2, prompts_per_step=2, group_size=2,
                     max_new_tokens=8, eval_every=0, save_every=0, micro_batch_size=4, grad_checkpointing=False,
                     lora_r=4, lora_alpha=8, dtype="fp32")
    tr = Trainer(cfg, _build_model(tiny_tok), tiny_tok, probs, probs)
    tr.train()
    rows = [json.loads(l) for l in open(tmp_path / "run" / "train.jsonl")]
    assert len(rows) == 2 and all(r["reward_mean"] == 0.0 for r in rows)   # a random tiny model writes no valid code
