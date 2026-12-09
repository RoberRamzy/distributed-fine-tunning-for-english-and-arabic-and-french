"""Deterministic global batch plan with no duplicate texts inside a batch (like NO_DUPLICATES).

Every rank computes the same plan from the same seed, then takes its own slice of each batch.
"""

from __future__ import annotations

from typing import List

import numpy as np


def build_plan(a_tid: np.ndarray, p_tid: np.ndarray, batch_size: int, seed: int, epochs: float = 1.0) -> List[np.ndarray]:
    n = len(a_tid)
    plan: List[np.ndarray] = []
    full_epochs = int(np.ceil(epochs))
    for e in range(full_epochs):
        order = np.random.RandomState(seed + e).permutation(n)
        pending = list(order)
        while len(pending) >= batch_size:
            batch, used, rest = [], set(), []
            for i in pending:
                if len(batch) < batch_size and a_tid[i] not in used and p_tid[i] not in used:
                    batch.append(i)
                    used.add(a_tid[i])
                    used.add(p_tid[i])
                else:
                    rest.append(i)
            if len(batch) < batch_size:  # cannot fill a batch without duplicates any more
                break
            plan.append(np.asarray(batch, dtype=np.int64))
            pending = rest
    steps = int(round(epochs * (n // batch_size)))
    return plan[:steps]
