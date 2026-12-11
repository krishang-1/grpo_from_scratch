"""RFT baseline: SFT (same LoRA, prompts, budget) on the model's own correct solutions.
Usage: python scripts/rft_train.py DATA.json --output_dir runs/RFT --dtype fp16 --steps 200 --prompts_per_step 8 --lr 1e-4"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sys, json
data = sys.argv.pop(1)
from grpo.config import parse_config
from grpo.data import load_gsm8k
from grpo.sft import SFTTrainer
cfg = parse_config()
rows = json.load(open(data))
_, dev, _ = load_gsm8k(cfg.dev_size)
print("RFT examples", len(rows), "mean chars", sum(len(r["solution"]) for r in rows) / max(len(rows), 1), flush=True)
SFTTrainer(cfg, train_problems=rows, dev_problems=dev).train()
