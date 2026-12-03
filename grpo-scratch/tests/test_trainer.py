"""End-to-end: the loop runs, resumes exactly, and actually learns."""
import json

import torch

from grpo.config import GRPOConfig, parse_config
from grpo.trainer import Trainer


def _cfg(tmp_path, **kw):
    base = dict(output_dir=str(tmp_path / "run"), steps=3, prompts_per_step=2, group_size=4,
                max_new_tokens=12, eval_every=0, save_every=1, micro_batch_size=3,
                grad_checkpointing=False, lora_r=4, lora_alpha=8, lr=1e-3, dtype="fp32")
    base.update(kw)
    return GRPOConfig(**base)


def _rand_reward(texts, golds, ids):
    return [float(hash(t) % 2) for t in texts]


def test_loop_runs_and_logs(tmp_path, tiny_tok, toy_problems):
    from conftest import _build_model
    cfg = _cfg(tmp_path, beta=0.04, num_iterations=2)
    tr = Trainer(cfg, _build_model(tiny_tok), tiny_tok, toy_problems, toy_problems, reward_fn=_rand_reward)
    tr.train()
    rows = [json.loads(l) for l in open(tmp_path / "run" / "train.jsonl")]
    assert [r["step"] for r in rows] == [1, 2, 3]
    assert (tmp_path / "run" / "checkpoint" / "lora.pt").exists()
    assert all("reward_mean" in r and "frac_zero_var_groups" in r for r in rows)


def test_resume_continues_from_checkpoint(tmp_path, tiny_tok, toy_problems):
    from conftest import _build_model
    cfg = _cfg(tmp_path, steps=2)
    Trainer(cfg, _build_model(tiny_tok), tiny_tok, toy_problems, reward_fn=_rand_reward).train()
    cfg2 = _cfg(tmp_path, steps=4)
    tr = Trainer(cfg2, _build_model(tiny_tok), tiny_tok, toy_problems, reward_fn=_rand_reward)
    assert tr.step == 2 and tr.sampler.cursor == 4
    tr.train()
    rows = [json.loads(l) for l in open(tmp_path / "run" / "train.jsonl")]
    assert [r["step"] for r in rows] == [1, 2, 3, 4]


def test_all_unanimous_batch_is_skipped(tmp_path, tiny_tok, toy_problems):
    from conftest import _build_model
    cfg = _cfg(tmp_path, steps=1, filter_zero_var=True)
    tr = Trainer(cfg, _build_model(tiny_tok), tiny_tok, toy_problems, reward_fn=lambda t, g, i: [1.0] * len(t))
    m = tr.train_step()
    assert m["skipped"] == 1 and m["frac_zero_var_groups"] == 1.0


def test_grpo_increases_a_learnable_reward(tmp_path, tiny_tok, toy_problems):
    """Sign check on the whole pipeline: reward = fraction of completion tokens with an
    even token id. If the gradient sign, masking or advantage layout were wrong anywhere,
    this would not go up.

    Embeddings are scaled x8: with the default init (std 0.02) and the final RMSNorm frozen,
    the largest reachable logit shift is ~0.13, which caps this reward near 0.53 no matter
    how correct the optimiser is (verified while writing this test). x8 makes it reachable."""
    from conftest import _build_model
    torch.manual_seed(0)
    model = _build_model(tiny_tok)
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(8)

    def reward(texts, golds, ids):
        return [sum(t % 2 == 0 for t in seq) / max(len(seq), 1) for seq in ids]

    cfg = _cfg(tmp_path, steps=60, prompts_per_step=4, group_size=8, max_new_tokens=8, save_every=0,
               lr=1e-2, beta=0.0, lora_r=8, lora_alpha=16, micro_batch_size=16)
    tr = Trainer(cfg, model, tiny_tok, toy_problems, reward_fn=reward)
    tr.train()
    rows = [json.loads(l) for l in open(tmp_path / "run" / "train.jsonl")]
    first = sum(r["reward_mean"] for r in rows[:5]) / 5
    last = sum(r["reward_mean"] for r in rows[-5:]) / 5
    assert last > first + 0.3, (first, last)


def test_cli_parsing():
    cfg = parse_config(["--group_size", "4", "--filter_zero_var", "true", "--beta", "0"])
    assert cfg.group_size == 4 and cfg.filter_zero_var is True and cfg.beta == 0.0


def test_auto_dtype_picks_fp16_on_turing_and_bf16_on_ampere(monkeypatch):
    """Regression: torch says bf16 is 'supported' on a T4, but it has no bf16 tensor cores."""
    from grpo.trainer import resolve_dtype
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))  # T4
    assert resolve_dtype("auto", cuda) == torch.float16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))  # A100
    assert resolve_dtype("auto", cuda) == torch.bfloat16
    assert resolve_dtype("fp16", cuda) == torch.float16 and resolve_dtype("bf16", cuda) == torch.bfloat16
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32
