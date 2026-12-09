"""Distributed GradCache step: symmetric in-batch-negative InfoNCE over the GLOBAL batch
+ cosine distillation toward frozen English teacher vectors.

Same loss as the laptop's CachedMNRLWithDistill (fine tune/train.py):
  mnrl    = 0.5 * (CE(scale * A @ P^T) + CE(scale * P @ A^T))   over all world*B pairs
  distill = w * sum_sides(1 - cos(emb, teacher)) / (2 * world*B)  (rows without teacher contribute 0)

Per step on every rank (B local pairs):
  1. embed anchors/positives in mini-batches WITHOUT grad, remembering each mini-batch's RNG state
  2. all_gather the embeddings, compute the global loss with only the LOCAL rows as leaves,
     backward -> d(loss)/d(local embeddings); x world_size because DDP averages gradients
  3. re-embed each mini-batch WITH grad under the same RNG state and backprop the cached
     gradient; DDP only all-reduces on the last mini-batch (no_sync for the others)
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .dist_utils import all_gather_cpu, all_reduce_sum
from .model import embed, pad_batch


class DistGradCache:
    def __init__(self, ddp_model, model, teacher: torch.Tensor, scale: float, distill_weight: float,
                 mini_batch_size: int, rank: int, world: int, device):
        self.ddp, self.model, self.teacher = ddp_model, model, teacher
        self.scale, self.w, self.mb = scale, distill_weight, mini_batch_size
        self.rank, self.world, self.device = rank, world, torch.device(device)

    # -- helpers -----------------------------------------------------------------------------
    def _rng_state(self):
        cuda = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        return torch.get_rng_state(), cuda

    def _replay(self, state):
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        ctx = torch.random.fork_rng(devices=devices)
        ctx.__enter__()
        torch.set_rng_state(state[0])
        if state[1] is not None:
            torch.cuda.set_rng_state(state[1], self.device)
        return ctx

    def _chunks(self, seqs: Sequence[np.ndarray]):
        return [seqs[i:i + self.mb] for i in range(0, len(seqs), self.mb)]

    @torch.no_grad()
    def _embed_nograd(self, seqs):
        reps, states = [], []
        for chunk in self._chunks(seqs):
            states.append(self._rng_state())
            ids, mask = pad_batch(chunk, self.device)
            reps.append(embed(self.model, ids, mask))
        return torch.cat(reps), states

    def _teacher_term(self, emb: torch.Tensor, labels: np.ndarray) -> torch.Tensor:
        mask = labels >= 0
        if not mask.any():
            return emb.sum() * 0.0
        idx = torch.from_numpy(labels[mask])
        tgt = self.teacher[idx].to(self.device, dtype=emb.dtype)
        sel = torch.from_numpy(np.nonzero(mask)[0]).to(self.device)
        return (1 - F.cosine_similarity(emb.index_select(0, sel), tgt, dim=-1)).sum()

    # -- the step ----------------------------------------------------------------------------
    def step(self, a_seqs: List[np.ndarray], p_seqs: List[np.ndarray],
             a_lab: np.ndarray, p_lab: np.ndarray) -> Dict[str, float]:
        B = len(a_seqs)
        a_loc, a_states = self._embed_nograd(a_seqs)
        p_loc, p_states = self._embed_nograd(p_seqs)

        a_all = all_gather_cpu(a_loc, self.world)
        p_all = all_gather_cpu(p_loc, self.world)
        a = a_loc.detach().clone().requires_grad_(True)
        p = p_loc.detach().clone().requires_grad_(True)
        A = torch.cat(a_all[: self.rank] + [a] + a_all[self.rank + 1:])
        P = torch.cat(p_all[: self.rank] + [p] + p_all[self.rank + 1:])
        n = A.shape[0]
        S = self.scale * (A @ P.t())
        target = torch.arange(n, device=self.device)
        mnrl = 0.5 * (F.cross_entropy(S, target) + F.cross_entropy(S.t(), target))
        distill_local = self.w * (self._teacher_term(a, a_lab) + self._teacher_term(p, p_lab)) / (2 * n)
        (mnrl + distill_local).backward()
        grad_a = a.grad * self.world
        grad_p = p.grad * self.world

        jobs = [(c, s, grad_a[i * self.mb:(i + 1) * self.mb]) for i, (c, s) in
                enumerate(zip(self._chunks(a_seqs), a_states))]
        jobs += [(c, s, grad_p[i * self.mb:(i + 1) * self.mb]) for i, (c, s) in
                 enumerate(zip(self._chunks(p_seqs), p_states))]
        for j, (chunk, state, g) in enumerate(jobs):
            last = j == len(jobs) - 1
            sync = nullcontext() if (last or not hasattr(self.ddp, "no_sync")) else self.ddp.no_sync()
            ctx = self._replay(state)
            try:
                with sync:
                    ids, mask = pad_batch(chunk, self.device)
                    (embed(self.ddp, ids, mask) * g).sum().backward()
            finally:
                ctx.__exit__(None, None, None)

        with torch.no_grad():
            acc = (S.argmax(1) == target).float().mean().item()
        return {"mnrl": float(mnrl.item()), "distill": all_reduce_sum(float(distill_local.item()), self.world),
                "in_batch_acc": acc, "global_batch": n, "local_batch": B}
