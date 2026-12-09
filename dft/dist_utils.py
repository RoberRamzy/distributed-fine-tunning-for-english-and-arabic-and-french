"""Process-group setup. The TCPStore server runs on the master PC (scripts/rendezvous_server.py);
workers connect as clients. Every launch uses a fresh key prefix (DFT_RUN_ID) so stale keys from an
earlier run on the long-lived store can never collide.

Env: RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT, DFT_RUN_ID, GLOO_SOCKET_IFNAME (network card of the VLAN).
Set DFT_STORE_ON_RANK0=1 to let worker rank 0 host the store instead of the master.
"""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def init_distributed(backend: str = "gloo", timeout_min: int = 60):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return rank, world
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ.get("MASTER_PORT", 29500))
    on_rank0 = os.environ.get("DFT_STORE_ON_RANK0", "0") == "1"
    store = dist.TCPStore(host, port, world, on_rank0 and rank == 0, timedelta(minutes=timeout_min))
    store = dist.PrefixStore(os.environ.get("DFT_RUN_ID", "default") + "/", store)
    dist.init_process_group(backend, store=store, rank=rank, world_size=world,
                            timeout=timedelta(minutes=timeout_min))
    return rank, world


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_gather_cpu(t: torch.Tensor, world: int):
    """all_gather through CPU tensors (gloo's CUDA all_gather support varies between builds)."""
    if world == 1:
        return [t]
    x = t.detach().float().cpu().contiguous()
    out = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(out, x)
    return [o.to(t.device) for o in out]


def all_reduce_sum(value: float, world: int) -> float:
    if world == 1:
        return value
    t = torch.tensor([value], dtype=torch.float64)
    dist.all_reduce(t)
    return float(t.item())
