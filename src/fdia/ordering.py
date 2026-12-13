"""Server-side view of a round's updates: (client_ids, deltas[K, P] float64).

In P5 the round state carries a content-defined canonical order (fl/canonical.py); trust, coordination and GNN read
updates in that order. Without it (P1-P4 runs) the id-sorted view those phases always used is returned unchanged.
Contains no labels and imports nothing label-bearing.
"""
from __future__ import annotations

import numpy as np


def deltas_of(by: dict, ids: list[str]) -> np.ndarray:
    return np.stack([by[c].delta.detach().cpu().numpy().astype(np.float64) for c in ids])


def server_view(st) -> tuple[list[str], np.ndarray]:
    if getattr(st, "canonical", None) is not None:
        return st.canonical
    by = {u.client_id: u for u in st.updates}
    ids = sorted(by)
    return ids, deltas_of(by, ids)
