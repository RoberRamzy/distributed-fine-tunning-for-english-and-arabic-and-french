"""[workers] Distributed LoRA fine-tuning of bge-m3 (one process per worker GPU).

Launched by scripts/04_train.sh on both workers, e.g. by hand:
  RANK=0 WORLD_SIZE=2 MASTER_ADDR=<master ip> MASTER_PORT=29500 DFT_RUN_ID=run1 \
      python -m dft.train --config configs/default.json
Add --resume to continue from the last checkpoint of the same run_name.
Add --bench-steps 3 to time a few real steps and print an estimate (nothing is saved).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from .batches import build_plan
from .config import TrainConfig
from .data_prep import read_jsonl
from .dist_utils import barrier, init_distributed
from .gradcache import DistGradCache
from .lora import inject_lora, lora_state_dict, load_lora_state_dict
from .metrics import all_pairs_bitext
from .model import encode_ids, load_encoder, load_tokenizer, tokenize
from .paths import DATA, RUNS
from .tokens import TokenStore


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return f


def log(path, rec) -> None:
    print(json.dumps(rec), flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def main() -> None:
    bench_steps = 0
    if "--bench-steps" in sys.argv:
        i = sys.argv.index("--bench-steps")
        bench_steps = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    cfg = TrainConfig.from_args()
    rank, world = init_distributed(cfg.backend)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.global_batch_size % world:
        raise SystemExit("global_batch_size must be divisible by WORLD_SIZE")
    B = cfg.global_batch_size // world

    run = RUNS / cfg.run_name
    ckpt_dir = run / "ckpt"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(cfg.to_json())
    barrier()

    # ---------------- data ----------------
    df = pd.read_parquet(DATA / "train.parquet")
    if cfg.max_samples:
        df = df.head(cfg.max_samples)
    a_tid, p_tid = df["a_tid"].to_numpy(), df["p_tid"].to_numpy()
    lab_a, lab_p = df["label_a"].to_numpy(), df["label_p"].to_numpy()
    store = TokenStore()
    teacher = torch.from_numpy(np.load(DATA / "teacher_en.npy"))  # CPU fp16
    plan = build_plan(a_tid, p_tid, cfg.global_batch_size, cfg.seed, cfg.epochs)
    total = len(plan)

    # ---------------- model ----------------
    model = load_encoder(device=device)
    wrapped = inject_lora(model, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout,
                          cfg.lora_targets.split(","), cfg.lora_top_layers)
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    ddp = DDP(model, device_ids=[0] if device.startswith("cuda") else None,
              broadcast_buffers=False, find_unused_parameters=False) if world > 1 else model
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(max(1, int(cfg.warmup_ratio * total)), total))
    gc = DistGradCache(ddp, model, teacher, cfg.scale, cfg.distill_weight, cfg.mini_batch_size, rank, world, device)

    start = 0
    latest = ckpt_dir / "latest.pt"
    if getattr(cfg, "resume", False) and latest.exists():
        ck = torch.load(latest, map_location="cpu")
        load_lora_state_dict(model, {k: v.to(device) for k, v in ck["lora"].items()})
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start = ck["step"]
        if rank == 0:
            print(f"resumed from step {start}", flush=True)

    # ---------------- dev check (rank 0) ----------------
    dev_seqs = None
    if rank == 0:
        tok = load_tokenizer()
        dev = read_jsonl(DATA / "dev_news.jsonl")[: cfg.dev_paragraphs]
        dev_seqs = {l: tokenize(tok, [r[l] for r in dev], cfg.max_seq_length) for l in ("ar", "en", "fr")}
        print(f"world {world} | {len(df)} pairs | {total} steps of {cfg.global_batch_size} "
              f"({B}/worker, mini {cfg.mini_batch_size}) | LoRA on {len(wrapped)} linears, "
              f"{n_train:,} trainable params", flush=True)

    def dev_check(step: int, extra: dict) -> None:
        if rank == 0:
            embs = {l: encode_ids(model, s, 16, device, progress=False) for l, s in dev_seqs.items()}
            m = all_pairs_bitext(embs, "dev")
            log(run / "dev_log.jsonl", {"step": step, **extra,
                                        "dev_acc_at_1": round(float(m["acc_at_1"].mean()), 3),
                                        "dev_true_cos": round(float(m["mean_true_cos"].mean()), 4),
                                        "dev_margin_vs_hardest": round(float(m["margin_vs_hardest"].mean()), 4),
                                        "dev_margin_vs_random": round(float(m["margin_vs_random"].mean()), 4)})
        barrier()

    def save(step: int) -> None:
        if rank == 0:
            tmp = ckpt_dir / "latest.tmp.pt"
            torch.save({"step": step, "lora": lora_state_dict(model), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "config": json.loads(cfg.to_json())}, tmp)
            os.replace(tmp, latest)
        barrier()

    if start == 0 and not bench_steps:
        dev_check(0, {"mnrl": None, "distill": None})

    # ---------------- loop ----------------
    window = []
    t_start = time.time()
    for step in range(start, total if not bench_steps else min(total, start + bench_steps)):
        t0 = time.time()
        idx = plan[step][rank * B:(rank + 1) * B]
        idx = idx[np.argsort(-np.maximum(store.length(a_tid[idx]), store.length(p_tid[idx])), kind="stable")]
        out = gc.step(store.batch(a_tid[idx], cfg.max_seq_length), store.batch(p_tid[idx], cfg.max_seq_length),
                      lab_a[idx], lab_p[idx])
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        window.append(out)
        if rank == 0:
            rec = {"step": step + 1, "of": total, "sec": round(dt, 1), "lr": sched.get_last_lr()[0],
                   "mnrl": round(out["mnrl"], 4), "distill": round(out["distill"], 4),
                   "in_batch_acc": round(out["in_batch_acc"], 3),
                   "eta_h": round(dt * (total - step - 1) / 3600, 2)}
            if device.startswith("cuda"):
                rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
            log(run / "train_log.jsonl", rec)
        if bench_steps:
            continue
        if (step + 1) % cfg.save_every == 0 or step + 1 == total:
            save(step + 1)
        if (step + 1) % cfg.eval_every == 0 or step + 1 == total:
            dev_check(step + 1, {"mnrl": float(np.mean([w["mnrl"] for w in window])),
                                 "distill": float(np.mean([w["distill"] for w in window])),
                                 "hours": round((time.time() - t_start) / 3600, 2)})
            window = []

    if bench_steps:
        if rank == 0:
            sec = (time.time() - t_start) / max(1, len(window))
            print(f"\nBENCH: {sec:.1f} s/step (first step includes warm-up). "
                  f"Hours for N pairs at this speed: "
                  + ", ".join(f"{n // 1000}k: {n / cfg.global_batch_size * sec / 3600:.1f} h"
                              for n in (30000, 60000, 120000, 232000)), flush=True)
        return
    if rank == 0:
        torch.save(lora_state_dict(model), run / "lora_final.pt")
        print(f"done: {run / 'lora_final.pt'}", flush=True)
    barrier()


if __name__ == "__main__":
    main()
