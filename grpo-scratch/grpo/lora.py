"""Minimal LoRA, written by hand (no peft).

Why LoRA here: on a 16 GB T4, full fine-tuning a 0.5B model with Adam
(fp32 master weights + two moments) is tight once activations are added.
LoRA also gives us the reference policy for free: with the adapters
switched off, the model *is* the frozen base model, so no second copy
of the weights is kept in memory.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / r
        self.enabled = True
        # adapters live in fp32 regardless of base dtype (optimizer master weights)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        h = self.dropout(x).to(self.lora_A.dtype) @ self.lora_A.t()
        return out + (h @ self.lora_B.t() * self.scaling).to(out.dtype)


def inject_lora(model: nn.Module, r: int = 32, alpha: float = 64.0, dropout: float = 0.0,
                targets=DEFAULT_TARGETS) -> int:
    """Freeze every base weight and wrap target Linear layers. Returns #wrapped."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
                n += 1
    if n == 0:
        raise ValueError(f"no Linear layers matched {targets}")
    return n


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if "lora_" in n]


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


@contextmanager
def adapters_disabled(model: nn.Module):
    """Run the frozen base model (= the GRPO reference policy)."""
    set_lora_enabled(model, False)
    try:
        yield
    finally:
        set_lora_enabled(model, True)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    missing = [k for k in params if "lora_" in k and k not in state]
    if missing:
        raise KeyError(f"checkpoint is missing {len(missing)} LoRA tensors, e.g. {missing[0]}")
    with torch.no_grad():
        for k, v in state.items():
            params[k].copy_(v.to(params[k].device, params[k].dtype))


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Fold adapters into the base weights and unwrap (for export / demo)."""
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                w = child.base.weight
                delta = (child.lora_B @ child.lora_A) * child.scaling
                w.add_(delta.to(w.dtype))
                setattr(module, child_name, child.base)
