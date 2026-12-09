"""Merge the trained LoRA into bge-m3 and save a normal sentence-transformers model folder.

Runs on CPU (the master is fine: ~5 GB RAM) or a worker:
  python -m dft.merge_export --run bge-m3-ar-en-fr-news-cluster [--ckpt latest]
Output: $SHARED_ROOT/runs/<run>/merged/  -> SentenceTransformer("<that path>") on any machine.
"""

from __future__ import annotations

import argparse
import json

import torch

from .lora import inject_lora, load_lora_state_dict, merge_lora
from .model import load_encoder, load_tokenizer, save_sentence_transformer
from .paths import RUNS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="final", help="'final' (lora_final.pt) or 'latest' (last checkpoint)")
    args = ap.parse_args()
    run = RUNS / args.run
    cfg = json.loads((run / "config.json").read_text())
    if args.ckpt == "final":
        sd = torch.load(run / "lora_final.pt", map_location="cpu")
    else:
        ck = torch.load(run / "ckpt" / "latest.pt", map_location="cpu")
        print(f"using checkpoint at step {ck['step']}")
        sd = ck["lora"]
    model = load_encoder(device="cpu")
    inject_lora(model, cfg["lora_r"], cfg["lora_alpha"], 0.0, cfg["lora_targets"].split(","), cfg["lora_top_layers"])
    load_lora_state_dict(model, sd)
    merge_lora(model)
    save_sentence_transformer(model, load_tokenizer(), run / "merged")
    print(f"merged model saved to {run / 'merged'}")


if __name__ == "__main__":
    main()
