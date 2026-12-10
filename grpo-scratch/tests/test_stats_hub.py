"""Paired statistics and loading checkpoints from Hub history (with the Hub faked)."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from grpo import hub, merge
from grpo.stats import compare, mcnemar_exact, paired_bootstrap


# ---------------------------------------------------------------- stats
def test_identical_models_show_no_difference():
    a = [1, 0, 1, 1, 0] * 40
    r = compare(a, a)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["p_value"] == 1.0


def test_mcnemar_exact_values():
    a = [0] * 10 + [1] * 90
    b = [1] * 10 + [1] * 90          # B fixes 10, breaks 0
    r = mcnemar_exact(a, b)
    assert (r["n01"], r["n10"]) == (10, 0)
    assert r["p_value"] == pytest.approx(2 / 2 ** 10)
    assert mcnemar_exact([1, 0] * 5, [0, 1] * 5)["p_value"] == 1.0   # 5 fixed, 5 broken: no evidence


def test_bootstrap_ci_brackets_a_clear_gain_and_pairing_matters():
    a = [0] * 60 + [1] * 140                         # 0.70
    b = [1] * 20 + [0] * 40 + [1] * 140              # 0.80: fixes 20, breaks none
    r = paired_bootstrap(a, b, n_boot=4000)
    assert r["diff"] == pytest.approx(0.10)
    assert 0 < r["ci_low"] < 0.10 < r["ci_high"]
    assert r["frac_boot_le_0"] == 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        compare([1, 0], [1])


def test_compare_script_reads_eval_jsonl_steps(tmp_path):
    p = tmp_path / "eval.jsonl"
    rows = [{"step": 0, "n_samples": 1, "pass@1": 0.5, "per_problem_correct": [1, 0] * 50},
            {"step": 50, "n_samples": 1, "pass@1": 0.6, "per_problem_correct": [1, 1, 1, 0, 1] * 20}]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "compare.py")
    out = subprocess.run([sys.executable, script, f"{p}:step=0", f"{p}:step=50"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "+30.0 points" in out.stdout and "McNemar" in out.stdout


# ---------------------------------------------------------------- hub
def test_parse_spec():
    assert hub.parse_spec("hf://u/r") == ("u/r", None, None)
    assert hub.parse_spec("hf://u/r@step=50") == ("u/r", 50, None)
    assert hub.parse_spec("hf://u/r@rev=ed6c526") == ("u/r", None, "ed6c526")
    with pytest.raises(ValueError):
        hub.parse_spec("hf://u/r@step=fifty")


def test_find_step_revision_matches_commit_titles():
    api = SimpleNamespace(list_repo_commits=lambda repo: [
        SimpleNamespace(title="step 75", commit_id="c75"), SimpleNamespace(title="step 50", commit_id="c50"),
        SimpleNamespace(title="initial commit", commit_id="c0")])
    assert hub.find_step_revision("u/r", 50, api) == "c50"
    with pytest.raises(ValueError):
        hub.find_step_revision("u/r", 25, api)


def test_resolve_checkpoint_downloads_the_right_revision(tmp_path, tiny_tok):
    from conftest import _build_model
    from grpo.lora import inject_lora, lora_parameters, lora_state_dict
    m = _build_model(tiny_tok)
    inject_lora(m, r=4, alpha=8)
    with torch.no_grad():
        for p in lora_parameters(m):
            p.normal_()
    state = lora_state_dict(m)
    calls = []

    def fake_download(repo_id, revision, local_dir, allow_patterns):
        calls.append((repo_id, revision))
        os.makedirs(os.path.join(local_dir, "checkpoint"), exist_ok=True)
        torch.save(state, os.path.join(local_dir, "checkpoint", "lora.pt"))
        with open(os.path.join(local_dir, "config.json"), "w") as f:
            json.dump({"lora_alpha": 8.0, "lora_r": 4}, f)

    api = SimpleNamespace(list_repo_commits=lambda repo: [SimpleNamespace(title="step 50", commit_id="c50")])
    ckpt = hub.resolve_checkpoint("hf://u/r@step=50", cache_dir=str(tmp_path), api=api, download=fake_download)
    assert calls == [("u/r", "c50")] and ckpt.endswith(os.path.join("step50", "checkpoint"))
    assert hub.resolve_checkpoint("runs/X/checkpoint") == "runs/X/checkpoint"     # local paths pass through
    d = merge.load_run_deltas(ckpt)                                                # merging reads it like a local run
    assert d.keys() == merge.lora_to_deltas(state, 2.0).keys()
