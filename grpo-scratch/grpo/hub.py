"""Use any checkpoint a run pushed to the Hugging Face Hub, including older ones.

Each push is a commit titled "step N", so the repo history holds every checkpoint even
though the files on main are overwritten. A checkpoint spec can be:

    runs/R0_s0/checkpoint                         local folder (unchanged)
    hf://krishang-raju/grpo-R0_s0                 latest push on main
    hf://krishang-raju/grpo-R0_s0@step=50         the commit titled "step 50"
    hf://krishang-raju/grpo-R0_s0@rev=ed6c526     a specific commit or branch

resolve_checkpoint() downloads only config.json + checkpoint/ and returns the local checkpoint dir.
"""
from __future__ import annotations

import os
import re

_SPEC = re.compile(r"^hf://(?P<repo>[^@]+?)(?:@(?:(?P<step>step=\d+)|rev=(?P<rev>[\w.\-/]+)))?$")


def parse_spec(spec: str) -> tuple[str, int | None, str | None]:
    m = _SPEC.match(spec)
    if not m:
        raise ValueError(f"not an hf:// checkpoint spec: {spec!r}")
    step = int(m.group("step").split("=")[1]) if m.group("step") else None
    return m.group("repo"), step, m.group("rev")


def find_step_revision(repo: str, step: int, api=None) -> str:
    """Commit id of the push titled 'step N' (the trainer's commit message)."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    for c in api.list_repo_commits(repo):
        if c.title.strip() == f"step {step}":
            return c.commit_id
    raise ValueError(f"{repo}: no commit titled 'step {step}' (pushes happen every save_every steps)")


def resolve_checkpoint(spec: str, cache_dir: str = "hub_checkpoints", api=None, download=None) -> str:
    if not spec.startswith("hf://"):
        return spec
    repo, step, rev = parse_spec(spec)
    if step is not None:
        rev = find_step_revision(repo, step, api)
    if download is None:
        from huggingface_hub import snapshot_download as download
    tag = f"step{step}" if step is not None else (rev or "main")
    local = os.path.join(cache_dir, repo.replace("/", "__"), tag)
    download(repo_id=repo, revision=rev, local_dir=local, allow_patterns=["config.json", "checkpoint/*"])
    ckpt = os.path.join(local, "checkpoint")
    if not os.path.exists(os.path.join(ckpt, "lora.pt")):
        raise FileNotFoundError(f"{spec}: downloaded, but no checkpoint/lora.pt in it")
    return ckpt
