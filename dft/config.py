"""Training configuration: json file + CLI overrides (--key value)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional


@dataclass
class TrainConfig:
    run_name: str = "bge-m3-ar-en-fr-news-cluster"
    max_samples: Optional[int] = 60000     # pairs taken from train.parquet (already shuffled)
    global_batch_size: int = 256           # split evenly over the workers
    mini_batch_size: int = 8               # GradCache chunk that must fit in 4 GB
    max_seq_length: int = 256
    epochs: float = 1.0
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    scale: float = 20.0                    # InfoNCE scale (= 1 / temperature)
    distill_weight: float = 1.0
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_targets: str = "query,key,value,dense"
    lora_top_layers: int = 0               # 0 = all 24 layers; e.g. 12 = only the top 12 (faster)
    grad_checkpointing: bool = True
    dev_paragraphs: int = 300
    eval_every: int = 25
    save_every: int = 25
    seed: int = 42
    backend: str = "gloo"                  # nccl is usually unavailable/unreliable on sm_30 builds

    @classmethod
    def from_args(cls, argv=None) -> "TrainConfig":
        ap = argparse.ArgumentParser()
        ap.add_argument("--config", type=str, default=None)
        ap.add_argument("--resume", action="store_true")
        for f in fields(cls):
            kind = {"Optional[int]": int, "int": int, "float": float, "str": str, "bool": None}[str(f.type)]
            if kind is None:
                ap.add_argument(f"--{f.name.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"),
                                default=None)
            else:
                ap.add_argument(f"--{f.name.replace('_', '-')}", type=kind, default=None)
        args = ap.parse_args(argv)
        cfg = cls()
        if args.config:
            for k, v in json.loads(Path(args.config).read_text()).items():
                if not hasattr(cfg, k):
                    raise KeyError(f"unknown config key {k!r} in {args.config}")
                setattr(cfg, k, v)
        for f in fields(cls):
            v = getattr(args, f.name)
            if v is not None:
                setattr(cfg, f.name, v)
        cfg.resume = args.resume  # type: ignore[attr-defined]
        return cfg

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
