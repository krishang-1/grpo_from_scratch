# December plan: GRPO from scratch on a free GPU budget

## The research question

> **On a free-tier budget (Kaggle 2×T4, ~30 GPU-hours/week), which GRPO design
> choices actually move a 0.5B model on GSM8K, and does RL give it new
> problem-solving ability or just make it pick answers it could already reach?**

Two parts, both measurable with this repo:

1. **What matters under tight compute.** Ablate the choices that recent
   papers argue about (KL penalty, std-normalised vs. mean-centred advantages,
   dropping zero-variance groups, group size) at a *fixed rollout budget*.
2. **Sharpening vs. new capability.** Compare base vs. trained pass@k curves
   (k = 1…64). If RL only sharpens, pass@1 rises but pass@64 stays flat or
   falls. This replicates, at 0.5B, the "Does RL really incentivize reasoning
   capacity beyond the base model?" result (Yue et al., NeurIPS 2025
   best-paper runner-up), with your own from-scratch implementation.

Model: `Qwen/Qwen2.5-0.5B-Instruct` (0.49B, Apache-2.0). Task: GSM8K with a
strict `\boxed{}` exact-match reward. Splits are fixed in `grpo/data.py`:
dev = 200 problems carved from train (for every decision), test = 1,319
(touched only at the very end).

## What "from scratch" means here (say this exactly in interviews)

Written by hand: rollout sampling with group layout, log-prob recomputation,
group-relative advantages (GRPO and Dr. GRPO), clipped surrogate, k3 KL
estimator, token- vs. sequence-level loss aggregation, zero-variance
filtering, LoRA (including using adapters-off as the reference policy),
the training loop, checkpoint/resume, unbiased pass@k.
Not written by hand: the transformer itself (HF `Qwen2ForCausalLM`), the
tokenizer, `generate()`. No TRL, no peft, no Unsloth.

## Milestones

| Dates | Milestone | Done when |
|---|---|---|
| Dec 4–6 | **M0: understand + baseline** | You can derive every line of `loss.py` on paper. Tests pass on Kaggle. Base model dev greedy pass@1 measured. A 3-step training run gives real step time and peak memory on a T4, with no NaNs in fp16. |
| Dec 7–12 | **M1: first real run** | R0 (below) for 200 steps: train reward rising, dev pass@1 clearly above base, samples read by eye for reward hacking. |
| Dec 13–22 | **M2: ablations** | R1–R4 done (two per Kaggle session, one per T4), R0 repeated with a second seed so you know the noise level. |
| Dec 23–27 | **M3: analysis** | pass@k curves base vs. best; final greedy test-set accuracy for base and best; plots. |
| Dec 28–31 | **M4: ship** | README results table + plots, short write-up (4–6 pages, arXiv style), LoRA weights on HF Hub, HF Space demo, resume bullets with real numbers. |

## Run grid (fixed rollout budget: 64 completions per step)

| Run | Change vs. R0 | Question it answers |
|---|---|---|
| R0 | `G=8, prompts=8, beta=0.04, adv=std, agg=token, mu=1` | baseline (2 seeds) |
| R1 | `--beta 0` | Is the KL term worth its cost? (beta=0 also skips the reference pass, so steps are faster) |
| R2 | `--adv_scale none` | Dr. GRPO: does std-normalisation hurt? |
| R3 | `--filter_zero_var true` | Does dropping unanimous groups help or just change the effective batch size? |
| R4 | `--group_size 4 --prompts_per_step 16` | More prompts with fewer samples each, vs. fewer prompts with more samples |
| R5 | best combination, 400 steps | headline model |

Decide everything on **dev**. Report **test** once, for base and R5 only.

## Extension: merging RL updates (added 3 Dec)

Each run's LoRA adapter is a task vector ΔW = s·B·A on the same base, so the runs can be
scaled, averaged, sparsified and merged with `scripts/merge_eval.py` (logic in `grpo/merge.py`).
Always merge the **dense** ΔW, never the A/B factors (averaging factors invents B₁A₂ cross terms).

| # | Question | Needs | Measure | Cost |
|---|---|---|---|---|
| Q1 | Dose response: base + α·ΔW for α ∈ {0 … 2}. Linear gains? Does α > 1 extrapolate? | R0 | dev pass@1 and pass@k (n=16) per α | ~1 h eval |
| Q2 | Soup: is avg(ΔW_R0, ΔW_R1) better than either run? | R0, R1 | dev pass@1 | ~15 min |
| Q3 | Sparsity: how much of ΔW can DARE drop (50–99%) before accuracy falls? | R0 | dev pass@1 vs drop rate; energy in top 1% / 10% of entries | ~30 min |
| Q4 | Do RL updates interfere less than SFT updates when merged across tasks? | GRPO + SFT adapters on GSM8K and a 2nd verifiable task (Countdown or unit-tested code) | retained accuracy on both tasks: task arithmetic vs TIES vs DARE+TIES | ~2 GRPO runs + 2 short SFT runs |

Q1 doubles as evidence for the main question: if RL only sharpens, pass@1 rises with α while
pass@16 stays flat or falls. Run Q1–Q3 right after M1. **Decision rule for Q4:** go if Q3 shows
the RL update is sparse (≥ 90% droppable with < 2 points lost on dev); otherwise Q4 becomes optional.

## Compute budget (rough, replace with real numbers after M0)

Estimate: about 1–1.5 min/step on a T4 for 64 rollouts × ~300 tokens, so a
200-step run takes about 4–5 h. Running two runs in parallel on 2×T4 inside
one 12 h session gives roughly 60 effective GPU-hours/week, enough for the
grid above plus seeds. **If M0 shows it's slower**, cut `max_new_tokens`
to 256 first, then `prompts_per_step`, and keep the 64-rollout budget
equal across all runs so the ablations stay comparable.

## What to watch in the logs (train.jsonl)

- `reward_mean` up and `frac_zero_var_groups` moving: if zero-variance
  groups go above ~0.8, most of each batch carries no gradient, which is
  the case R3 is about.
- `completion_len` collapsing towards very short answers or exploding into
  truncation (`frac_truncated`): both are classic GRPO failure modes.
- `kl` growing without dev accuracy following suggests reward hacking.
  Open `samples.jsonl`.
- `grad_norm` = NaN/inf means an fp16 problem. See risks.

## Risks and the fallback for each

| Risk | Fallback |
|---|---|
| fp16 overflow on T4 (no bf16) | GradScaler is on. If NaNs persist, lower lr; then try `--dtype fp32` (2 GB of weights fits easily, but generation gets slower). |
| Step time too high | `max_new_tokens 256`, `beta 0`; later, batch generation with a KV-cache-friendly prompt order. |
| Reward hacking (e.g. several `\boxed{}`) | Strict reward already takes only the *last* box. Read samples every eval. |
| Kaggle 12 h limit | Every run checkpoints every 25 steps; `--hub_repo` pushes to HF so the next session resumes (see kaggle/KAGGLE.md). |
| No gain over base | Still a result if it's measured cleanly; check the lr sweep (1e-5, 2e-5, 5e-5) on 50-step runs before calling it. |

## Interview prep: questions this project must let you answer cold

1. Write the GRPO loss. Why is ratio = 1 and clipping inactive when mu = 1?
   (`tests/test_math.py::test_single_pass_gradient_is_minus_advantage`)
2. Why use a group mean instead of a value network? What does it cost?
3. What is the k3 KL estimator, and why is it non-negative and low-variance?
4. What is the length bias in sequence-level aggregation (Dr. GRPO)?
5. What happens to the gradient when every sample in a group gets the same reward?
6. How did you verify that trainer and sampler log-probs agree?
   (`test_recomputed_logps_match_sampler`, matching to 1e-4)
7. Why LoRA, and how do you get the reference model without a second copy?
8. Your pass@k result: sharpening or new capability, and how confident are you (seeds, n)?
