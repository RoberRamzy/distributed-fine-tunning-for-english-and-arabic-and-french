"""Check one node before running anything. Prints PASS / FAIL / WARN per item; exit code 1 on any FAIL.

  python setup/check_env.py --role master
  python setup/check_env.py --role worker                  # local checks (GPU, model, LoRA step)
  RANK=0 WORLD_SIZE=2 MASTER_ADDR=<master> MASTER_PORT=29500 DFT_RUN_ID=check$(date +%s) \
      python setup/check_env.py --role worker --dist        # + cross-node gloo test (start on both workers)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FAILED = []


def check(name, fn, warn_only=False):
    try:
        msg = fn()
        print(f"PASS  {name}" + (f"  ({msg})" if msg else ""), flush=True)
    except Exception as e:  # noqa: BLE001
        tag = "WARN" if warn_only else "FAIL"
        print(f"{tag}  {name}: {type(e).__name__}: {e}", flush=True)
        if os.environ.get("DFT_DEBUG"):
            traceback.print_exc()
        if not warn_only:
            FAILED.append(name)


def py_version():
    v = sys.version_info
    assert (3, 8) <= (v.major, v.minor) <= (3, 10), f"python {v.major}.{v.minor}; torch 1.12.1 needs 3.8-3.10"
    return f"{v.major}.{v.minor}.{v.micro}"


def imports():
    import numpy, pandas, pyarrow, transformers, tokenizers, huggingface_hub, safetensors, sklearn, tqdm  # noqa
    assert int(numpy.__version__.split(".")[0]) < 2, f"numpy {numpy.__version__}: torch 1.12 needs numpy<2"
    return f"transformers {transformers.__version__}, tokenizers {tokenizers.__version__}, numpy {numpy.__version__}"


def shared_root():
    from dft.paths import SHARED_ROOT
    assert SHARED_ROOT.exists(), f"{SHARED_ROOT} missing (NFS not mounted?)"
    probe = SHARED_ROOT / f".write_probe_{os.uname().nodename}"
    probe.write_text("ok")
    probe.unlink()
    return str(SHARED_ROOT)


def torch_basics():
    import torch
    assert torch.__version__.startswith("1.12"), f"torch {torch.__version__} (expected 1.12.x)"
    import torch.distributed as dist
    assert dist.is_available() and dist.is_gloo_available(), "torch.distributed / gloo not built"
    return f"torch {torch.__version__}, cuda {torch.version.cuda}, nccl {dist.is_nccl_available()}"


def torch_numpy():
    import numpy as np
    import torch
    t = torch.from_numpy(np.arange(4, dtype=np.float32))
    assert float(t.sum()) == 6.0
    return "torch<->numpy OK"


def gpu_kernels():
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "CUDA not available"
    cap = torch.cuda.get_device_capability(0)
    arch = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
    x = torch.randn(64, 1024, device="cuda", requires_grad=True)
    w = torch.randn(1024, 1024, device="cuda", requires_grad=True)
    y = F.layer_norm(x @ w, (1024,)).softmax(-1)
    emb = torch.nn.Embedding(1000, 64).cuda()
    (y.sum() + emb(torch.randint(0, 1000, (8, 16), device="cuda")).sum()).backward()
    torch.cuda.synchronize()
    mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    return f"{torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}, {mem:.1f} GB, built for {arch}"


def model_step():
    import numpy as np
    import torch
    from dft.lora import inject_lora
    from dft.model import embed, load_encoder, load_tokenizer, pad_batch, tokenize
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    model = load_encoder(device=device)
    tok = load_tokenizer()
    inject_lora(model, 32, 64, 0.05, ["query", "key", "value", "dense"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    seqs = tokenize(tok, ["مرحبا بالعالم " * 60, "hello world " * 80, "bonjour le monde " * 60] * 3, 256)[:8]
    ids, mask = pad_batch(seqs, device)
    e = embed(model, ids, mask)
    e.sum().backward()
    n = sum(p.grad is not None for p in model.parameters() if p.requires_grad)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device == "cuda" else 0
    assert n > 0
    return f"bge-m3 fwd+bwd, mini-batch 8 x 256 tokens, peak {peak:.2f} GB, {time.time() - t0:.0f}s"


def dist_test():
    import torch
    import torch.distributed as dist
    from dft.dist_utils import all_gather_cpu, init_distributed
    rank, world = init_distributed("gloo", timeout_min=5)
    assert world > 1, "set WORLD_SIZE>1"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.ones(1, device=device) * (rank + 1)
    dist.all_reduce(t)
    assert int(t.item()) == world * (world + 1) // 2
    g = all_gather_cpu(torch.full((4, 8), float(rank), device=device), world)
    assert [int(x[0, 0]) for x in g] == list(range(world))
    big = torch.zeros(14_000_000, device=device)
    t0 = time.time()
    dist.all_reduce(big)
    if device == "cuda":
        torch.cuda.synchronize()
    return f"rank {rank}/{world}: all_reduce/all_gather OK, 56 MB all_reduce {time.time() - t0:.2f}s"


def master_store():
    import torch  # noqa
    from torch.distributed import TCPStore  # noqa
    return "TCPStore available"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["master", "worker"], required=True)
    ap.add_argument("--dist", action="store_true")
    args = ap.parse_args()
    check("python version", py_version)
    check("python packages", imports)
    check("shared root (NFS) writable", shared_root)
    if args.role == "master":
        check("torch (CPU) for the rendezvous store", master_store)
    else:
        check("torch 1.12 + gloo", torch_basics)
        check("torch <-> numpy ABI", torch_numpy)
        check("GPU kernels on this card", gpu_kernels)
        check("bge-m3 + LoRA forward/backward in VRAM", model_step)
        if args.dist:
            check("cross-node gloo through the master's store", dist_test)
    print("\nRESULT:", "ALL PASS" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
