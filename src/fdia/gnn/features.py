"""The 12 GNN node features (approved specification, Area 6) and the P3 graph as GNN input.

Per client k in round r, from information the server has at round r only:
  1 T_cur  2 T_mem  3 z  5 trust_variance  7 reliability      <- the client's P2 M5 trust record of round r
  4 similarity  = (1 + cos(Δ_k, median(Δ))) / 2               <- spec Area 4 definition, from the updates
  6 stability   <- M5 record
  8 update_norm_ratio = ||Δ_k|| / (median_j ||Δ_j|| + epsilon)   (epsilon = trust.epsilon)
  9-12 coord_1..coord_4   <- the P3 client indicators of round r (M8); all zero for M7
Graph: exactly the P3 coordination graph of round r (edges s_ij >= theta_sim, weight s_ij), with self-loops
added (weight 1) by the GCN normalisation.
No labels, attacker ids, record data, evaluation output or aggregation outcome is an input.
"""
from __future__ import annotations

import numpy as np

from ..trust.robust import median_reference

FEATURES = ["T_cur", "T_mem", "z", "similarity", "trust_variance", "stability", "reliability",
            "update_norm_ratio", "coord_1", "coord_2", "coord_3", "coord_4"]
COORD_SLICE = slice(8, 12)


def node_features(client_ids: list[str], deltas: np.ndarray, m5_records: list[dict],
                  indicators: dict[str, dict], epsilon: float, reference: np.ndarray | None = None) -> np.ndarray:
    D = np.asarray(deltas, dtype=np.float64)
    if [r["client_id"] for r in m5_records] != list(client_ids):
        raise ValueError("M5 records must be aligned with client ids")
    ref = median_reference(D) if reference is None else np.asarray(reference, dtype=np.float64)
    nr = np.linalg.norm(ref)
    norms = np.linalg.norm(D, axis=1)
    cos = np.where((norms > 0) & (nr > 0), (D @ ref) / np.maximum(norms * nr, 1e-300), 0.0)
    sim = (1.0 + np.clip(cos, -1, 1)) / 2.0
    ratio = norms / (np.median(norms) + epsilon)
    X = np.zeros((len(client_ids), 12), dtype=np.float64)
    for i, (cid, rec) in enumerate(zip(client_ids, m5_records)):
        ind = indicators[cid]
        if rec["reliability"] is None:
            raise ValueError("reliability is undefined without trust thresholds; GNN features need a calibrated run")
        X[i] = [rec["T_cur"], rec["T_mem"], rec["z"], sim[i], rec["trust_variance"], rec["stability"],
                rec["reliability"], ratio[i],
                float(ind["coord_1"]), float(ind["coord_2"]), float(ind["coord_3"]), float(ind["coord_4"])]
    return X


def variant_features(X: np.ndarray, variant: str | None) -> np.ndarray:
    """M7: coordination features forced to zero; M8: P3 indicators kept as they are.

    `None` means the matrix is already exactly what the model takes and is returned unchanged; that is
    the finalized architecture's 3-feature client matrix, which has no variants.
    """
    if variant is None:
        return X
    if variant == "M7":
        X = X.copy()
        X[:, COORD_SLICE] = 0.0
        return X
    if variant == "M8":
        return X
    raise ValueError(variant)


def graph_edges(graph: dict, client_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """P3 graph -> (2, 2E) edge_index (both directions) and edge weights; self-loops are added by the GCN."""
    idx = {c: i for i, c in enumerate(client_ids)}
    src, dst, w = [], [], []
    for e in graph["edges"]:
        a, b = idx[e["source"]], idx[e["target"]]
        src += [a, b]; dst += [b, a]; w += [e["weight"], e["weight"]]
    return np.array([src, dst], dtype=np.int64).reshape(2, -1), np.array(w, dtype=np.float32)
