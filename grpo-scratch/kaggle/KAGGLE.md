# Running on Kaggle (2×T4)

Notebook: `grpo-from-scratch-runs` (private). Settings: **Accelerator → GPU T4 x2**, **Internet → On**,
secret **`HF_TOKEN`** attached (Add-ons → Secrets), with write access, used to push checkpoints so later
sessions can resume. Kaggle cells run on Linux: shell cells start with `%%bash`.

Paths: the repo is `krishang-1/grpo_from_scratch`, with the code in its `grpo-scratch/` subfolder.

## Cell 1: load the HF token (Python cell)
```python
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('HF_TOKEN loaded: checkpoints will be pushed to the HF Hub')
except Exception as e:
    print('No HF_TOKEN secret, checkpoints stay in /kaggle/working:', type(e).__name__)
```
Environment variables set in a Python cell are inherited by later `%%bash` cells.

## Cell 2: fresh clone + tests
```bash
%%bash
cd /kaggle/working
rm -rf grpo_from_scratch
git clone -q https://github.com/krishang-1/grpo_from_scratch.git
cd grpo_from_scratch/grpo-scratch
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest tests -q -p no:warnings 2>&1 | tail -n 2
```

## Cell 3: two runs in parallel, one per GPU (the M1 cell)
```bash
%%bash
cd /kaggle/working/grpo_from_scratch/grpo-scratch
mkdir -p runs
HUB0=''
HUB1=''
if [ -n "$HF_TOKEN" ]; then HUB0='--hub_repo krishang-raju/grpo-R0_s0'; HUB1='--hub_repo krishang-raju/grpo-R1_s0'; fi
COMMON='--steps 200 --temperature 0.8 --max_new_tokens 512 --micro_batch_size 16 --eval_every 50'
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --output_dir runs/R0_s0 $COMMON $HUB0 > runs/R0_s0.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --output_dir runs/R1_s0 --beta 0 $COMMON $HUB1 > runs/R1_s0.log 2>&1 &
P2=$!
wait $P1 $P2
grep '\[eval\]' runs/R0_s0.log runs/R1_s0.log
python scripts/plot.py runs/R0_s0 runs/R1_s0 --out runs/R0_vs_R1.png
```
Run unattended with **Save Version → Save & Run All (Commit)** (up to 12 h; `/kaggle/working` becomes the
version output). Training output goes to the `.log` files, so Kaggle's log shows nothing until the end;
progress is visible through the checkpoints pushed to the HF repos every 25 steps.

## Resume or reuse finished runs (Python cell, before relaunching or evaluating)
```python
from huggingface_hub import snapshot_download
for run in ["R0_s0", "R1_s0"]:
    snapshot_download(repo_id=f"krishang-raju/grpo-{run}",
                      local_dir=f"/kaggle/working/grpo_from_scratch/grpo-scratch/runs/{run}")
```
Re-running a training command with the same `--output_dir` continues from `runs/<name>/checkpoint/`
(same data order, RNG state and optimizer moments).

## Merging experiments Q1–Q3 (after M1; one GPU each)
```bash
%%bash
cd /kaggle/working/grpo_from_scratch/grpo-scratch
CUDA_VISIBLE_DEVICES=0 python scripts/merge_eval.py --mode scale --runs runs/R0_s0/checkpoint --alphas 0,0.25,0.5,0.75,1,1.25,1.5,2 --out runs/merge_q1.jsonl > runs/q1.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 bash -c 'python scripts/merge_eval.py --mode soup --runs runs/R0_s0/checkpoint,runs/R1_s0/checkpoint --out runs/merge_q2.jsonl && python scripts/merge_eval.py --mode dare --runs runs/R0_s0/checkpoint --ps 0,0.5,0.7,0.9,0.99 --out runs/merge_q3.jsonl' > runs/q23.log 2>&1 &
P2=$!
wait $P1 $P2
cat runs/merge_q1.jsonl runs/merge_q2.jsonl runs/merge_q3.jsonl
```
Then the pass@k version of Q1 (slower, sampled): add `--n_samples 16 --ks 1,4,16 --temperature 1.0`.

## Plots
```bash
%%bash
cd /kaggle/working/grpo_from_scratch/grpo-scratch
python scripts/plot.py runs/R0_s0 runs/R1_s0 --out plots/R0_vs_R1.png
```

## Second task: MBPP (Python, graded by unit tests)
Same scripts, add `--task mbpp`. The model's code runs in a subprocess on the Kaggle machine
(timeout + CPU/memory limits); run this only on Kaggle or another disposable machine.
```bash
%%bash
cd /kaggle/working/grpo_from_scratch/grpo-scratch
CUDA_VISIBLE_DEVICES=0 python scripts/eval.py --task mbpp --split dev --out runs/base_mbpp_dev.json
```
Training: `python scripts/train.py --task mbpp --output_dir runs/M0_mbpp --dtype fp16 --micro_batch_size 8 ...`

## Is the gain real? Full test set + paired test (after M1)
Every checkpoint push is a commit titled "step N", so any step can be evaluated, not just the last.
```bash
%%bash
cd /kaggle/working/grpo_from_scratch/grpo-scratch
CUDA_VISIBLE_DEVICES=0 python scripts/eval.py --split test --out runs/base_test.json > runs/e0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/eval.py --split test --checkpoint hf://krishang-raju/grpo-R0_s0@step=50 --out runs/R0_s50_test.json > runs/e1.log 2>&1 &
wait
python scripts/compare.py runs/base_test.json runs/R0_s50_test.json
```

## SFT baseline (GRPO vs SFT at a matched budget; also needed for Q4)
```bash
%%bash
cd /kaggle/working/grpo_from_scratch/grpo-scratch
CUDA_VISIBLE_DEVICES=0 python scripts/sft.py --output_dir runs/SFT_gsm8k --dtype fp16 --steps 200 --prompts_per_step 8 --micro_batch_size 4 --lr 1e-4 --eval_every 50 > runs/SFT_gsm8k.log 2>&1
python scripts/summarize_runs.py runs/SFT_gsm8k
```

## Difficulty filter + length penalty (after pushing this update)
```bash
%%bash
cd /kaggle/working/grpo_from_scratch/grpo-scratch
CUDA_VISIBLE_DEVICES=0 python scripts/difficulty.py --dtype fp16 --shard 0 --n_shards 2 --rates_out runs/rates0.json --out runs/ids0.json > runs/diff0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/difficulty.py --dtype fp16 --shard 1 --n_shards 2 --rates_out runs/rates1.json --out runs/ids1.json > runs/diff1.log 2>&1 &
wait
python scripts/difficulty.py --merge runs/rates0.json runs/rates1.json --lo 0.1 --hi 0.9 --out runs/train_ids.json
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --output_dir runs/R4_s0 --steps 600 --dtype fp16 --temperature 0.8 --max_new_tokens 512 --micro_batch_size 8 --eval_every 100 --lr 2e-5 --beta 0.04 --filter_zero_var true --overlong_buffer 128 --train_ids runs/train_ids.json
```
