# GRPO from scratch

Group Relative Policy Optimization, implemented by hand (no TRL, no peft),
training `Qwen2.5-0.5B-Instruct` on GSM8K with verifiable rewards on a
**free-tier budget** (Kaggle 2×T4).

**Question:** under tight compute, which GRPO design choices matter for a
0.5B model, and does RL add new problem-solving ability or only sharpen
what the base model can already sample? See [PLAN.md](PLAN.md).

## Results (full GSM8K test set, 1,319 problems)

![Greedy accuracy on GSM8K test: base 43.1%, SFT 31.0%, RFT 40.1%, GRPO 50.4%](docs/results.png)

| Model | Greedy accuracy | Majority vote over 16 samples |
|---|---|---|
| Qwen2.5-0.5B-Instruct (base) | 43.1% | 54.6% |
| SFT on GSM8K reference solutions | 31.0% | – |
| SFT on the model's own correct solutions (RFT, best of 4 learning rates) | 40.1% | – |
| **GRPO, 200 steps (KL 0.04 + zero-variance filtering)** | **50.4%** | **63.1%** |

- **GRPO vs base, greedy:** +7.3 points, paired bootstrap 95% CI [+4.6, +10.0], McNemar p = 2e-7. About 3 GPU-hours on one free T4.
- **Under a 16-sample majority vote:** GRPO still adds +8.5 points (63.1% vs 54.6%). Voting numbers are reported separately: they cost 16× the inference compute and are not comparable with greedy results elsewhere.
- **SFT baselines at the same budget** (same LoRA, prompts, 200 steps; SFT at two learning rates, RFT at four) all *lower* accuracy; GRPO beats every one of them by 10.3–19.6 points (paired comparisons).
- **The KL penalty is what keeps training stable:** without it, one of two seeds collapsed to 29.3% as answers grew to ~400 tokens and got truncated. With KL, both seeds improved (48.1%, 50.4%).
- **Longer training doesn't help:** 600-step runs score 50.2% / 50.4%, the same as 200 steps.
- **Same recipe on Qwen2.5-1.5B-Instruct** (unchanged hyperparameters, two seeds): greedy 66.9% → 74.1% / 71.6% after 200 steps and 73.6% / 73.8% after 400 steps (+6.7 and +7.0 points at 400 steps; paired 95% CIs [+4.5, +9.1] and [+4.6, +9.4]). The gain is about the same size as at 0.5B and stops growing after about 200 steps. Majority vote over 16 samples for the base 1.5B model is 78.5%; it was not run for the trained 1.5B checkpoints.
- **Mostly sharpening:** pass@1 rises 11–18 points, pass@16 only 6–9.
- **The eval path is clean:** a LoRA checkpoint with zero update reproduces the base model's 43.1% exactly (0 of 1,319 answers differ; `scripts/zero_lora_check.py`).

Every number comes from a logged run; comparisons between models are paired on the same problems (`scripts/compare.py`). Full write-up with ablations, the learning-rate sweep and the merging study: see the technical report.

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
scripts/          train.py, sft.py, rft_gen.py, rft_train.py, maj_vote.py (any model / checkpoint), zero_lora_check.py, difficulty.py, eval.py, compare.py,
                  plot.py, merge_eval.py, profile_step.py, summarize_runs.py
tests/            77 offline tests on a tiny random Qwen2 model (CPU, under a minute)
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
