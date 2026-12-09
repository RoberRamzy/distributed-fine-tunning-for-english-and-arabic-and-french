"""[workers] Encode every text of the token store with the frozen base model.

Each worker takes tids where tid % WORLD_SIZE == RANK (no process group needed) and writes
float16 parts to $SHARED_ROOT/emb_shards/. Parts already on disk are skipped, so a crashed or
rebooted worker just restarts the same command.

  RANK=0 WORLD_SIZE=2 python -m dft.encode_shards
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from .model import encode_ids, load_encoder
from .paths import EMB
from .tokens import TokenStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--part-size", type=int, default=20000)
    args = ap.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    store = TokenStore()
    tids = np.arange(len(store))[rank::world]
    EMB.mkdir(parents=True, exist_ok=True)
    model = load_encoder(device=device)
    print(f"rank {rank}/{world}: {len(tids)} texts on {device}", flush=True)
    t0 = time.time()
    for pi, start in enumerate(range(0, len(tids), args.part_size)):
        out = EMB / f"w{world}_r{rank}_part{pi:04d}.npz"
        if out.exists():
            continue
        part = tids[start:start + args.part_size]
        emb = encode_ids(model, store.batch(part), args.batch_size, device, progress=False)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, tids=part, emb=emb.astype(np.float16))
        os.replace(tmp, out)
        done = start + len(part)
        rate = done / (time.time() - t0)
        print(f"rank {rank}: {done}/{len(tids)} texts, {rate:.0f}/s, ETA {(len(tids) - done) / rate / 60:.0f} min",
              flush=True)
    print(f"rank {rank}: done", flush=True)


if __name__ == "__main__":
    main()
