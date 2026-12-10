"""SFT baseline with the same LoRA and prompts as GRPO. Matched-budget example (Kaggle, one T4):
    python scripts/sft.py --output_dir runs/SFT_gsm8k --dtype fp16 --steps 200 --prompts_per_step 8 --lr 1e-4
MBPP:
    python scripts/sft.py --task mbpp --output_dir runs/SFT_mbpp --dtype fp16 --steps 150 --lr 1e-4
Takes the same flags as train.py (GRPO-only flags are ignored). Checkpoints work with eval.py,
merge_eval.py and compare.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from grpo.config import parse_config  # noqa: E402
from grpo.sft import SFTTrainer  # noqa: E402

if __name__ == "__main__":
    cfg = parse_config()
    print(cfg.to_json())
    SFTTrainer(cfg).train()
