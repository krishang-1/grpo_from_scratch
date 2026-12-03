"""Train with GRPO.  Example (Kaggle, one T4):
    python scripts/train.py --output_dir runs/g8_kl004 --steps 200
Re-running the same command with the same --output_dir resumes from the last checkpoint.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from grpo.config import parse_config  # noqa: E402
from grpo.trainer import Trainer  # noqa: E402

if __name__ == "__main__":
    cfg = parse_config()
    print(cfg.to_json())
    Trainer(cfg).train()
