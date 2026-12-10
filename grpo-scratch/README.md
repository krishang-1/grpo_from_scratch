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
  tasks.py        task registry: gsm8k (math) and mbpp (Python, graded by unit tests)
  code_exec.py    runs candidate code against tests: subprocess, timeout, limits, anti-early-exit token
  advantages.py   group-relative advantages (GRPO std / Dr. GRPO mean-only), zero-variance mask
  loss.py         clipped surrogate + k3 KL, token- vs sequence-level aggregation
  lora.py         hand-written LoRA; adapters-off = reference policy (no second model copy)
  policy.py       rollouts (contiguous groups), EOS masking, per-token log-probs
  trainer.py      the loop: rollout -> reward -> advantage -> ref/old logps -> update; checkpoint/resume
  evaluate.py     greedy accuracy, unbiased pass@k (Chen et al., 2021)
  merge.py        task vectors from LoRA (dense deltas), alpha-scaling, soups, DARE, TIES, weight patcher
  sft.py          SFT baseline: same LoRA and prompts, cross-entropy on reference solutions
  stats.py        paired bootstrap CI + exact McNemar for comparing two models on the same problems
  hub.py          load any pushed checkpoint from HF history: hf://<repo>@step=N
  data.py         fixed train/dev/test splits, resumable prompt sampler
scripts/          train.py, sft.py, difficulty.py, eval.py, compare.py, plot.py, merge_eval.py, profile_step.py, summarize_runs.py
tests/            77 offline tests on a tiny random Qwen2 model (CPU, ~6 s)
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
- **Coding reward:** wrong answers, syntax errors, infinite loops and `sys.exit(0)`-before-the-asserts all score 0;
  the prompt shows one test and grading uses all of them, so hard-coding the shown output fails.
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
python scripts/eval.py --split test --checkpoint hf://krishang-raju/grpo-R0_s0@step=50 --out runs/R0_s50_test.json
python scripts/compare.py runs/base_test.json runs/R0_s50_test.json        # paired CI + McNemar p-value
python scripts/sft.py --output_dir runs/SFT_gsm8k --dtype fp16 --steps 200 --lr 1e-4
```

## Stabilisers added after the seed study (10 Dec)
- `--overlong_buffer 128` adds a soft length penalty over the last 128 tokens before `--max_new_tokens`
  (0 at 384 tokens, -1 at 512). The no-KL seed-1 run collapsed by drifting into truncation
  (lengths 290 -> 402, truncation 5% -> 21%); this warns the policy before it gets there.
- `scripts/difficulty.py` scores every training problem with the base model (8 samples each) and
  writes the ids whose pass rate is in [0.1, 0.9]; train on them with `--train_ids runs/train_ids.json`.
  Problems the model always or never solves give all-equal group rewards and no gradient.
