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
