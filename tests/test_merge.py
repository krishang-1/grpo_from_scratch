"""Merging: dense deltas reproduce the adapter, patching restores exactly, and each operation's defining property."""
import json

import pytest
import torch

from grpo import merge
from grpo.data import to_messages
from grpo.lora import inject_lora, lora_parameters, lora_state_dict
from grpo.policy import encode_prompts


def _enc(tok):
    return encode_prompts(tok, [to_messages("What is 2 + 3?"), to_messages("Natalia sold 48 clips. Total?")], 128, "cpu")


def _adapter(tok, seed, std=0.2):
    from conftest import _build_model
    m = _build_model(tok, seed=0)
    inject_lora(m, r=4, alpha=8)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in lora_parameters(m):
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return m, lora_state_dict(m), 8 / 4


def test_dense_delta_reproduces_adapter_and_patch_restores(tiny_tok):
    from conftest import _build_model
    enc = _enc(tiny_tok)
    adapted, state, s = _adapter(tiny_tok, seed=1)
    want = adapted(**enc).logits
    base = _build_model(tiny_tok, seed=0)
    base_logits = base(**enc).logits
    patcher = merge.WeightPatcher(base)
    patcher.apply(merge.lora_to_deltas(state, s))                    # alpha = 1 == the trained adapter
    assert torch.allclose(base(**enc).logits, want, atol=1e-4)
    patcher.apply(merge.scale(merge.lora_to_deltas(state, s), 0.0))  # alpha = 0 == base, from the saved copy
    assert torch.allclose(base(**enc).logits, base_logits, atol=1e-6)
    patcher.apply(merge.lora_to_deltas(state, s))
    patcher.restore()
    assert torch.allclose(base(**enc).logits, base_logits, atol=1e-6)


def test_load_run_deltas_reads_scaling_from_config(tmp_path, tiny_tok):
    _, state, _ = _adapter(tiny_tok, seed=2)
    ckpt = tmp_path / "run" / "checkpoint"
    ckpt.mkdir(parents=True)
    torch.save(state, ckpt / "lora.pt")
    (tmp_path / "run" / "config.json").write_text(json.dumps({"lora_alpha": 8.0, "lora_r": 4}))
    d = merge.load_run_deltas(ckpt)
    ref = merge.lora_to_deltas(state, 2.0)
    assert d.keys() == ref.keys() and all(torch.allclose(d[k], ref[k]) for k in d)


def test_averaging_factors_is_wrong():
    """Why we merge dense deltas: averaging A and B separately invents cross terms."""
    g = torch.Generator().manual_seed(0)
    A1, A2 = torch.randn(4, 16, generator=g), torch.randn(4, 16, generator=g)
    B1, B2 = torch.randn(16, 4, generator=g), torch.randn(16, 4, generator=g)
    right = (B1 @ A1 + B2 @ A2) / 2
    wrong = ((B1 + B2) / 2) @ ((A1 + A2) / 2)
    assert not torch.allclose(right, wrong, atol=1e-1)
    assert torch.allclose(wrong, (B1 @ A1 + B2 @ A2 + B1 @ A2 + B2 @ A1) / 4, atol=1e-5)


def test_soup_and_task_arithmetic():
    d1 = {"m": torch.tensor([1.0, -2.0, 0.0])}
    d2 = {"m": torch.tensor([3.0, 2.0, 4.0])}
    assert torch.equal(merge.average([d1, d2])["m"], torch.tensor([2.0, 0.0, 2.0]))
    assert torch.equal(merge.average([d1, d1])["m"], d1["m"])
    assert torch.equal(merge.add([d1, d2], lam=0.5)["m"], torch.tensor([2.0, 0.0, 2.0]))
    with pytest.raises(ValueError):
        merge.average([d1, {"other": torch.zeros(3)}])


def test_dare_identity_at_zero_and_unbiased():
    d = {"m": torch.randn(200, 200, generator=torch.Generator().manual_seed(0)) + 1.0}
    assert torch.equal(merge.dare(d, 0.0)["m"], d["m"])
    out = merge.dare(d, 0.9, seed=3)["m"]
    kept = (out != 0).float().mean().item()
    assert kept == pytest.approx(0.1, abs=0.01)
    assert out.mean().item() == pytest.approx(d["m"].mean().item(), rel=0.1)  # expectation preserved
    assert torch.equal(merge.dare(d, 0.9, seed=3)["m"], out)                   # deterministic given seed


def test_ties_trim_elect_disjoint_mean():
    single = {"m": torch.tensor([0.5, -3.0, 0.1, 2.0])}
    assert torch.equal(merge.ties([single], density=1.0)["m"], single["m"])
    assert torch.equal(merge.ties([single], density=0.5)["m"], torch.tensor([0.0, -3.0, 0.0, 2.0]))
    a = {"m": torch.tensor([2.0, 1.0, -1.0])}
    b = {"m": torch.tensor([4.0, -3.0, -1.0])}
    out = merge.ties([a, b], density=1.0)["m"]
    # entry 0: both +, mean 3 | entry 1: sum -2 -> sign -, only b agrees -> -3 | entry 2: both -, mean -1
    assert torch.equal(out, torch.tensor([3.0, -3.0, -1.0]))


def test_delta_stats_concentration():
    d = {"m": torch.cat([torch.full((10,), 10.0), torch.full((990,), 0.01)])}
    s = merge.delta_stats(d)
    assert s["n_params"] == 1000 and s["energy_top1pct"] > 0.99


def test_merge_eval_modes_yield_expected_configs():
    import argparse
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("merge_eval", os.path.join(os.path.dirname(__file__), "..", "scripts", "merge_eval.py"))
    me = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(me)
    d1 = {"m": torch.tensor([1.0, -2.0, 0.5, 0.0])}
    d2 = {"m": torch.tensor([2.0, 1.0, -0.5, 1.0])}
    ns = dict(runs="runs/A/checkpoint,runs/B/checkpoint", alphas="0,1,2", ps="0,0.5", density=0.5, lam=1.0, seed=0)
    got = {m: [n for n, _, _ in me.configs(argparse.Namespace(mode=m, **ns), [d1, d2])] for m in ("scale", "soup", "dare", "ties")}
    assert got["scale"] == ["A x0", "A x1", "A x2"]
    assert got["soup"] == ["A", "B", "soup(A+B)"]
    assert got["dare"] == ["A dare p=0", "A dare p=0.5"]
    assert got["ties"] == ["A", "B", "task_arith", "ties d=0.5", "dare+ties d=0.5"]
    scaled = [d for _, _, d in me.configs(argparse.Namespace(mode="scale", **ns), [d1, d2])]
    assert torch.equal(scaled[2]["m"], 2 * d1["m"])
