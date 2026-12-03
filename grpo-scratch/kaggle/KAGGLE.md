# Running on Kaggle (2×T4)

Notebook settings: **Accelerator → GPU T4 x2**, **Internet → On**.
Add a secret named `HF_TOKEN` (Add-ons → Secrets) holding a Hugging Face token with
write access. It's needed only for pushing checkpoints so a later session can resume.

Kaggle cells run on Linux. Use a `%%bash` first line for shell cells, as below.

## Cell 1: get the code and check it
```bash
%%bash
cd /kaggle/working
rm -rf grpo-scratch
git clone https://github.com/krishang-1/grpo-scratch.git
cd grpo-scratch
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
python -m pytest tests -q
```

## Cell 2: HF token for checkpoint pushes (Python cell)
```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```
Environment variables set in a Python cell are inherited by later `%%bash` cells in the same session.

## Cell 3 (M0): baseline + timing
```bash
%%bash
cd /kaggle/working/grpo-scratch
mkdir -p runs
python scripts/eval.py --split dev --out runs/base_dev_greedy.json
python scripts/train.py --output_dir runs/timing --steps 3 --eval_every 0 --save_every 0
```
Write down `t_total` per step and the peak memory (`nvidia-smi` in another cell while it runs).

## Cell 4: two runs in parallel, one per GPU
```bash
%%bash
cd /kaggle/working/grpo-scratch
mkdir -p runs
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --output_dir runs/R0_s0 --steps 200 --hub_repo krishang-raju/grpo-R0_s0 > runs/R0_s0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --output_dir runs/R1_s0 --steps 200 --beta 0 --hub_repo krishang-raju/grpo-R1_s0 > runs/R1_s0.log 2>&1 &
wait
tail -n 3 runs/R0_s0.log runs/R1_s0.log
```
`wait` keeps the cell alive until both finish. That matters for **Save Version → Save & Run All
(Commit)**, which runs headless for up to 12 h and keeps `/kaggle/working` as the version output.
In an interactive session, check progress from another cell with `tail -n 5 runs/R0_s0.log`.

## Cell 5: resume in a new session (Python cell, before relaunching the same command)
```python
from huggingface_hub import snapshot_download
for run in ["R0_s0", "R1_s0"]:
    snapshot_download(repo_id=f"krishang-raju/grpo-{run}",
                      local_dir=f"/kaggle/working/grpo-scratch/runs/{run}")
```
Then re-run Cell 4 unchanged. The trainer finds `runs/<name>/checkpoint/` and continues from that
step: same data order, same RNG state, same optimizer moments.

## Plots
```bash
%%bash
cd /kaggle/working/grpo-scratch
python scripts/plot.py runs/R0_s0 runs/R1_s0 --out plots/R0_vs_R1.png
```
