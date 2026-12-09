"""Minimal LoRA (no peft dependency; works on torch 1.12)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scaling = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # same init as peft
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        self.base.weight += (self.lora_B @ self.lora_A) * self.scaling
        return self.base


def _layer_index(name: str):
    m = re.search(r"encoder\.layer\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def inject_lora(model: nn.Module, r: int, alpha: int, dropout: float, targets: Iterable[str],
                top_layers: int = 0) -> List[str]:
    """Wrap every nn.Linear inside encoder.layer.* whose last name part is in `targets`.

    top_layers > 0 restricts LoRA to the last `top_layers` layers. All base weights are frozen.
    """
    targets = set(targets)
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = model.config.num_hidden_layers
    first = n_layers - top_layers if top_layers else 0
    wrapped = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or name.split(".")[-1] not in targets:
            continue
        li = _layer_index(name)
        if li is None or li < first:
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.split(".")[-1], LoRALinear(module, r, alpha, dropout))
        wrapped.append(name)
    return wrapped


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor]) -> None:
    missing = [k for k in sd if k not in model.state_dict()]
    if missing:
        raise KeyError(f"{len(missing)} LoRA keys not in model, e.g. {missing[:2]}")
    model.load_state_dict(sd, strict=False)


def merge_lora(model: nn.Module) -> nn.Module:
    """Fold every LoRALinear back into a plain nn.Linear (in place)."""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.split(".")[-1], module.merged_linear())
    return model


def load_peft_adapter(model: nn.Module, adapter_dir: Path) -> nn.Module:
    """Load a peft LoRA adapter (e.g. the old Egyptian LoRA export) and merge it into `model`."""
    import json
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    inject_lora(model, cfg["r"], cfg["lora_alpha"], 0.0, cfg["target_modules"])
    raw = load_file(str(adapter_dir / "adapter_model.safetensors"))
    sd = {}
    for k, v in raw.items():
        k = k.replace("base_model.model.", "").replace(".lora_A.weight", ".lora_A").replace(".lora_B.weight", ".lora_B")
        sd[k] = v
    device = next(model.parameters()).device
    load_lora_state_dict(model, {k: v.to(device) for k, v in sd.items()})
    return merge_lora(model)
