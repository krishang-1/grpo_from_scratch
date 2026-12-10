"""Merging GRPO updates: task vectors, alpha-scaling, soups, DARE, TIES.

A run's update ("task vector") is the dense weight change its LoRA adapter makes:
    delta_W = scaling * B @ A        for every wrapped Linear

Always merge these dense deltas, never the LoRA factors. Averaging two adapters'
A and B separately gives (B1+B2)(A1+A2)/4, which contains cross terms B1@A2 that
neither run learned (tests/test_merge.py::test_averaging_factors_is_wrong shows it).
At 0.5B params the dense deltas are ~1.4 GB in fp32 per run: fine on CPU.

Every function here maps {module_path: delta tensor} -> {module_path: delta tensor},
and WeightPatcher applies a delta dict to a plain (LoRA-free) HF model and restores it.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

Deltas = dict[str, torch.Tensor]


# ---------------------------------------------------------------- building task vectors
def lora_to_deltas(state: dict[str, torch.Tensor], scaling: float) -> Deltas:
    """LoRA state dict (keys '<module>.lora_A' / '<module>.lora_B') -> dense deltas keyed by module path."""
    out: Deltas = {}
    for k, A in state.items():
        if not k.endswith(".lora_A"):
            continue
        prefix = k[: -len(".lora_A")]
        B = state[prefix + ".lora_B"]
        out[prefix] = (B.float() @ A.float()) * scaling
    if not out:
        raise ValueError("no LoRA tensors found in state dict")
    return out


def load_run_deltas(checkpoint_dir: str | Path) -> Deltas:
    """Read <run>/checkpoint/lora.pt and the run's config.json (for alpha / r).
    Also accepts hf://<repo>[@step=N|@rev=X] (see grpo/hub.py), e.g. a run's step-50 checkpoint."""
    from .hub import resolve_checkpoint
    ckpt = Path(resolve_checkpoint(str(checkpoint_dir)))
    cfg = json.loads((ckpt.parent / "config.json").read_text())
    state = torch.load(ckpt / "lora.pt", map_location="cpu")
    return lora_to_deltas(state, cfg["lora_alpha"] / cfg["lora_r"])


# ---------------------------------------------------------------- operations on task vectors
def scale(d: Deltas, alpha: float) -> Deltas:
    return {k: v * alpha for k, v in d.items()}


def average(ds: list[Deltas], weights: list[float] | None = None) -> Deltas:
    """Weighted average of task vectors (a 'model soup' of runs that share the base)."""
    if not ds:
        raise ValueError("nothing to average")
    weights = weights or [1.0 / len(ds)] * len(ds)
    if len(weights) != len(ds):
        raise ValueError("one weight per task vector")
    _check_same_keys(ds)
    return {k: sum(w * d[k] for w, d in zip(weights, ds)) for k in ds[0]}


def add(ds: list[Deltas], lam: float = 1.0) -> Deltas:
    """Task arithmetic: base + lam * sum(task vectors)."""
    _check_same_keys(ds)
    return {k: lam * sum(d[k] for d in ds) for k in ds[0]}


def dare(d: Deltas, p: float, seed: int = 0) -> Deltas:
    """Drop And REscale (Yu et al., 2024): zero each entry with prob p, scale survivors by 1/(1-p).
    Keeps the expected delta unchanged; how much accuracy survives measures how redundant the update is."""
    if not 0.0 <= p < 1.0:
        raise ValueError("p must be in [0, 1)")
    if p == 0.0:
        return {k: v.clone() for k, v in d.items()}
    g = torch.Generator().manual_seed(seed)
    out = {}
    for k in sorted(d):
        v = d[k]
        keep = torch.rand(v.shape, generator=g) >= p
        out[k] = v * keep / (1.0 - p)
    return out


def ties(ds: list[Deltas], density: float = 0.2, lam: float = 1.0) -> Deltas:
    """TIES-merging (Yadav et al., 2023): per tensor,
    1. trim: keep each task vector's top-`density` entries by magnitude, zero the rest
    2. elect sign: per entry, the sign of the sum of trimmed values
    3. disjoint mean: average only the entries that agree with the elected sign."""
    if not 0.0 < density <= 1.0:
        raise ValueError("density must be in (0, 1]")
    _check_same_keys(ds)
    out = {}
    for k in ds[0]:
        stack = torch.stack([_trim(d[k], density) for d in ds])       # [n, ...]
        sign = torch.sign(stack.sum(dim=0))
        agree = (torch.sign(stack) == sign) & (stack != 0)
        summed = (stack * agree).sum(dim=0)
        count = agree.sum(dim=0).clamp(min=1)
        out[k] = lam * summed / count
    return out


def delta_stats(d: Deltas) -> dict:
    """Size of an update: total Frobenius norm and fraction of the norm in the top 1% / 10% of entries."""
    flat = torch.cat([v.reshape(-1) for v in d.values()])
    sq = flat.pow(2)
    total = sq.sum()
    srt = sq.sort(descending=True).values
    n = flat.numel()
    return {
        "n_params": n,
        "fro_norm": total.sqrt().item(),
        "energy_top1pct": (srt[: max(1, n // 100)].sum() / total).item(),
        "energy_top10pct": (srt[: max(1, n // 10)].sum() / total).item(),
    }


def _trim(v: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0:
        return v.clone()
    k = max(1, int(round(v.numel() * density)))
    thresh = v.abs().reshape(-1).kthvalue(v.numel() - k + 1).values
    return torch.where(v.abs() >= thresh, v, torch.zeros_like(v))


def _check_same_keys(ds: list[Deltas]) -> None:
    keys = set(ds[0])
    for d in ds[1:]:
        if set(d) != keys:
            raise ValueError("task vectors cover different modules; were the runs trained with the same LoRA targets?")


# ---------------------------------------------------------------- applying to a model
class WeightPatcher:
    """Apply a delta dict to a plain HF model in place, and restore the base weights exactly.

    Weights are always set as (original + delta) from a saved copy, so applying many configs
    in a row never accumulates rounding error.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._orig: dict[str, torch.Tensor] = {}

    def apply(self, d: Deltas) -> None:
        with torch.no_grad():
            for path, delta in d.items():
                w = self.model.get_submodule(path).weight
                if path not in self._orig:
                    self._orig[path] = w.detach().cpu().clone()
                if delta.shape != w.shape:
                    raise ValueError(f"{path}: delta {tuple(delta.shape)} vs weight {tuple(w.shape)}")
                base = self._orig[path].to(w.device, torch.float32)
                w.copy_((base + delta.to(w.device, torch.float32)).to(w.dtype))
            for path in set(self._orig) - set(d):  # modules touched by a previous config but not this one
                w = self.model.get_submodule(path).weight
                w.copy_(self._orig[path].to(w.device, w.dtype))

    def restore(self) -> None:
        with torch.no_grad():
            for path, orig in self._orig.items():
                w = self.model.get_submodule(path).weight
                w.copy_(orig.to(w.device, w.dtype))
