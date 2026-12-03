"""Invariants of the GRPO math: advantages, loss, pass@k."""
import math

import pytest
import torch

from grpo.advantages import group_advantages
from grpo.evaluate import pass_at_k
from grpo.loss import aggregate_loss, grpo_per_token_loss


# ---------------------------------------------------------------- advantages
def test_advantages_are_group_normalised():
    r = torch.tensor([1., 0., 0., 1.,   0., 0., 0., 1.])
    adv, zv = group_advantages(r, 4)
    g = adv.view(2, 4)
    assert torch.allclose(g.mean(1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(g.std(1, unbiased=False), torch.ones(2), atol=1e-3)
    assert not zv.any()
    assert adv[0] > 0 and adv[1] < 0


def test_zero_variance_groups_get_zero_advantage():
    r = torch.tensor([1., 1., 1., 1.,   0., 1., 0., 0.])
    adv, zv = group_advantages(r, 4)
    assert zv[:4].all() and not zv[4:].any()
    assert torch.equal(adv[:4], torch.zeros(4))


def test_dr_grpo_scale_is_mean_centering_only():
    r = torch.tensor([1., 0., 0., 0.])
    adv, _ = group_advantages(r, 4, scale="none")
    assert torch.allclose(adv, torch.tensor([0.75, -0.25, -0.25, -0.25]))


def test_bad_layout_raises():
    with pytest.raises(ValueError):
        group_advantages(torch.zeros(7), 4)


# ---------------------------------------------------------------- loss
def _toy(B=3, T=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    logp = (-torch.rand(B, T, generator=g) * 3).requires_grad_(True)
    mask = torch.ones(B, T)
    mask[0, 3:] = 0
    adv = torch.tensor([1.0, -0.5, 0.0])
    return logp, mask, adv


def test_single_pass_gradient_is_minus_advantage():
    """mu=1, beta=0: d loss / d logp_t == -A_i * mask_t / denom (pure REINFORCE w/ group baseline)."""
    logp, mask, adv = _toy()
    per_tok, m = grpo_per_token_loss(logp, None, None, adv, mask, beta=0.0)
    loss = aggregate_loss(per_tok, mask, "token", mask.sum().item())
    loss.backward()
    expected = -adv.unsqueeze(1) * mask / mask.sum()
    assert torch.allclose(logp.grad, expected, atol=1e-6)
    assert m["ratio_mean"].item() == pytest.approx(1.0)
    assert m["clip_frac"].item() == 0.0


def test_kl_is_zero_when_policy_equals_reference():
    logp, mask, adv = _toy()
    _, m = grpo_per_token_loss(logp, None, logp.detach().clone(), adv, mask, beta=0.1)
    assert m["kl"].item() == pytest.approx(0.0, abs=1e-7)


def test_kl_k3_is_nonnegative_and_matches_formula():
    logp, mask, adv = _toy()
    ref = logp.detach() + 0.3
    _, m = grpo_per_token_loss(logp, None, ref, adv, mask, beta=0.1)
    d = 0.3
    assert m["kl"].item() == pytest.approx(math.exp(d) - d - 1, rel=1e-5)


def test_clipping_blocks_gradient_outside_trust_region():
    """Positive advantage, ratio already above 1+eps: the clipped branch is flat -> zero grad."""
    logp_old = torch.zeros(1, 2)
    logp_new = torch.tensor([[0.5, 0.0]], requires_grad=True)  # ratio e^0.5 ~ 1.65 > 1.2, then ratio 1
    per_tok, m = grpo_per_token_loss(logp_new, logp_old, None, torch.tensor([1.0]), torch.ones(1, 2), beta=0.0)
    per_tok.sum().backward()
    assert logp_new.grad[0, 0].item() == 0.0
    assert logp_new.grad[0, 1].item() == pytest.approx(-1.0)
    assert m["clip_frac"].item() == pytest.approx(0.5)


def test_masked_tokens_get_no_gradient():
    logp, mask, adv = _toy()
    per_tok, _ = grpo_per_token_loss(logp, None, logp.detach() - 0.1, adv, mask, beta=0.04)
    aggregate_loss(per_tok, mask, "token", mask.sum().item()).backward()
    assert torch.all(logp.grad[mask == 0] == 0)


def test_microbatch_aggregation_equals_full_batch():
    for mode in ("token", "seq"):
        logp, mask, adv = _toy(B=4, seed=1)
        adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
        per_tok, _ = grpo_per_token_loss(logp, None, None, adv, mask, beta=0.0)
        denom = mask.sum().item() if mode == "token" else 4.0
        full = aggregate_loss(per_tok, mask, mode, denom)
        parts = sum(aggregate_loss(per_tok[i:i + 2], mask[i:i + 2], mode, denom) for i in (0, 2))
        assert torch.allclose(full, parts), mode


# ---------------------------------------------------------------- pass@k
def test_pass_at_k_estimator():
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(4, 1, 2) == pytest.approx(1 - math.comb(3, 2) / math.comb(4, 2))
    assert pass_at_k(5, 4, 2) == 1.0          # n - c < k
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 5)
