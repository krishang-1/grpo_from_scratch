# GRPO from scratch

Group Relative Policy Optimization, implemented by hand (no TRL, no peft),
training `Qwen2.5-0.5B-Instruct` on GSM8K with verifiable rewards on a
**free-tier budget** (Kaggle 2×T4).

**Question:** under tight compute, which GRPO design choices matter for a
0.5B model, and does RL add new problem-solving ability or only sharpen
what the base model can already sample? See [PLAN.md](PLAN.md).

> Status: implementation complete and tested; experiments start Dec 2026.
> No results are claimed yet.

## Layout
```
grpo/
  rewards.py      strict \boxed{} exact-match reward, robust number parsing
  advantages.py   group-relative advantages (GRPO std / Dr. GRPO mean-only), zero-variance mask
  loss.py         clipped surrogate + k3 KL, token- vs sequence-level aggregation
  lora.py         hand-written LoRA; adapters-off = reference policy (no second model copy)
  policy.py       rollouts (contiguous groups), EOS masking, per-token log-probs
  trainer.py      the loop: rollout -> reward -> advantage -> ref/old logps -> update; checkpoint/resume
  evaluate.py     greedy accuracy, unbiased pass@k (Chen et al., 2021)
  merge.py        task vectors from LoRA (dense deltas), alpha-scaling, soups, DARE, TIES, weight patcher
  data.py         fixed train/dev/test splits, resumable prompt sampler
scripts/          train.py, eval.py, plot.py, merge_eval.py
tests/            50 offline tests on a tiny random Qwen2 model (CPU, ~6 s)
kaggle/KAGGLE.md  exact notebook cells for 2×T4, parallel runs, resume across sessions
```

## How it's verified
The tests check the properties that hand-written RL code usually gets silently wrong:

- **Sampler/trainer log-prob agreement:** recomputed log-probs (left padding,
  explicit position ids, sliced logits) match what `generate()` sampled from, to 1e-4.
- **Gradient:** with one pass per batch, d loss/d logp equals −A·mask/N exactly;
  clipping zeroes the gradient outside the trust region; masked tokens get none.
- **KL:** zero when policy = reference; matches the closed form of k3.
- **LoRA:** identity at init; adapters-off reproduces the base model exactly;
  merged weights reproduce the adapted model.
- **Merging:** dense deltas reproduce the adapter exactly; patching restores the base bit-for-bit;
  averaging LoRA factors (instead of products) is shown to be wrong; DARE is unbiased; TIES trims, elects, disjoint-means.
- **Loop:** micro-batch aggregation equals the full-batch loss; resume restores
  step, data order and RNG; end to end, GRPO raises a learnable toy reward
  from about 0.3 to above 0.99.

```
python -m pytest tests -q
```

## Quickstart
```
python scripts/eval.py --split dev                         # base model, greedy
python scripts/train.py --output_dir runs/R0_s0 --steps 200
python scripts/eval.py --split dev --checkpoint runs/R0_s0/checkpoint
python scripts/eval.py --split dev --n_samples 64 --ks 1,4,16,64   # pass@k
python scripts/plot.py runs/R0_s0
```
