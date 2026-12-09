"""CPU correctness tests (no GPU, no network). Run on any node:
    python tests/test_equivalence.py
1. LoRA merge: merged model == LoRA model outputs.
2. GradCache (1 process, mini-batches) gradient == plain full-batch autograd gradient.
3. Distributed GradCache over 2 gloo processes (each holds half the batch) == plain full-batch gradient.
Uses a tiny random XLM-R so it runs in seconds.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dft.lora import LoRALinear, inject_lora, merge_lora  # noqa: E402
from dft.model import embed, pad_batch  # noqa: E402

N, MB, SCALE, W = 8, 2, 20.0, 1.0


def tiny_model(seed=0):
    from transformers import XLMRobertaConfig, XLMRobertaModel
    torch.manual_seed(seed)
    cfg = XLMRobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=64, max_position_embeddings=80, hidden_dropout_prob=0.0,
                           attention_probs_dropout_prob=0.0, pad_token_id=1)
    m = XLMRobertaModel(cfg, add_pooling_layer=False)
    inject_lora(m, 4, 8, 0.0, ["query", "key", "value", "dense"])
    for mod in m.modules():  # non-zero B so every LoRA weight gets a gradient
        if isinstance(mod, LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.1)
    return m.train()


def data():
    rng = np.random.RandomState(0)
    a = [np.concatenate([[0], rng.randint(5, 100, rng.randint(3, 20)), [2]]).astype(np.int32) for _ in range(N)]
    p = [np.concatenate([[0], rng.randint(5, 100, rng.randint(3, 20)), [2]]).astype(np.int32) for _ in range(N)]
    teacher = F.normalize(torch.randn(10, 32, generator=torch.Generator().manual_seed(1)), dim=-1).half()
    la = np.array([0, 1, -1, 2, 3, -1, 4, 5])
    lp = np.array([0, 1, 6, 2, -1, 7, 4, 5])
    return a, p, teacher, la, lp


def reference_grads():
    m = tiny_model()
    a, p, teacher, la, lp = data()
    A = embed(m, *pad_batch(a, "cpu"))
    P = embed(m, *pad_batch(p, "cpu"))
    S = SCALE * A @ P.t()
    t = torch.arange(N)
    mnrl = 0.5 * (F.cross_entropy(S, t) + F.cross_entropy(S.t(), t))
    dist_ = 0
    for E, L in ((A, la), (P, lp)):
        msk = L >= 0
        dist_ = dist_ + (1 - F.cosine_similarity(E[torch.from_numpy(msk)], teacher[torch.from_numpy(L[msk])].float())).sum()
    (mnrl + W * dist_ / (2 * N)).backward()
    return {n: q.grad.clone() for n, q in m.named_parameters() if q.requires_grad}, float(mnrl)


def cached_grads(rank=0, world=1, out=None):
    from dft.gradcache import DistGradCache
    m = tiny_model()
    ddp = m
    if world > 1:
        from dft.dist_utils import init_distributed
        init_distributed("gloo", timeout_min=2)
        ddp = torch.nn.parallel.DistributedDataParallel(m, broadcast_buffers=False)
    a, p, teacher, la, lp = data()
    B = N // world
    sl = slice(rank * B, (rank + 1) * B)
    gc = DistGradCache(ddp, m, teacher, SCALE, W, MB, rank, world, "cpu")
    res = gc.step(a[sl], p[sl], la[sl], lp[sl])
    grads = {n: q.grad.clone() for n, q in m.named_parameters() if q.requires_grad}
    if out:
        torch.save((grads, res["mnrl"]), out)
    return grads, res["mnrl"]


def _worker(rank, world, port, tmp):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                      DFT_STORE_ON_RANK0="1", DFT_RUN_ID="test")
    cached_grads(rank, world, os.path.join(tmp, f"g{rank}.pt"))


def compare(name, g1, g2, l1, l2):
    diff = max((g1[k] - g2[k]).abs().max().item() for k in g1)
    ok = diff < 1e-4 and abs(l1 - l2) < 1e-5
    print(f"{'PASS' if ok else 'FAIL'}  {name}: max |grad diff| = {diff:.2e}, loss {l1:.6f} vs {l2:.6f}")
    return ok


def main():
    ok = True
    m = tiny_model().eval()
    ids, mask = pad_batch(data()[0], "cpu")
    with torch.no_grad():
        before = embed(m, ids, mask)
        merge_lora(m)
        after = embed(m, ids, mask)
    d = (before - after).abs().max().item()
    print(f"{'PASS' if d < 1e-5 else 'FAIL'}  LoRA merge: max |diff| = {d:.2e}")
    ok &= d < 1e-5

    ref, ref_loss = reference_grads()
    g, l = cached_grads()
    ok &= compare("GradCache 1 process vs full batch", ref, g, ref_loss, l)

    with tempfile.TemporaryDirectory() as tmp:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        mp.spawn(_worker, args=(2, port, tmp), nprocs=2, join=True)
        g0, l0 = torch.load(os.path.join(tmp, "g0.pt"))
        g1, _ = torch.load(os.path.join(tmp, "g1.pt"))
        ok &= compare("GradCache 2 gloo processes vs full batch (rank 0)", ref, g0, ref_loss, l0)
        ok &= compare("GradCache 2 gloo processes vs full batch (rank 1)", ref, g1, ref_loss, l0)
    print("\nRESULT:", "ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
