"""The finalized architecture's client-level GNN node features: exactly three per client.

    index 0   trust               T_k, the Step 1 voltage trust, read from the trust record
    index 1   update_norm         ||dW_k||_2 over the canonical client update
    index 2   recent_similarity   mean of client k's eligible rolling 5-round average similarities

Nothing else enters the matrix. The twelve features of the earlier architecture -- T_cur, T_mem, z,
similarity, trust_variance, stability, reliability, update_norm_ratio and the four coordination
indicators -- are not read here, and no concatenation brings them back.

The attacker/honest label is the supervised target and never a feature: it is not an argument to any
function in this module, and nothing here can reach a ground-truth source.

No cosine is computed here. The similarity feature comes from the Step 2 rolling layer through
`RollingSimilarity.rolling_average_similarity`, which is the project's single cosine implementation.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..similarity.graph import MIN_SIMILARITY, eligible

#: Feature names, in the exact order of the columns of the node feature matrix.
FEATURES = ("trust", "update_norm", "recent_similarity")
#: Number of input features the client-level GNN takes.
NUM_FEATURES = len(FEATURES)

#: Value used for `recent_similarity` when a client has no eligible rolling relationship at all -- a
#: lone client (K = 1), a client whose pairs are all below the eligibility threshold, or one whose pairs
#: have never been observed. It keeps the GNN input finite and deterministic. It is a feature fallback
#: only: it does not mean the graph holds an edge of weight 0, and it never creates one.
NO_RELATIONSHIP = 0.0


def update_norms(deltas: np.ndarray) -> np.ndarray:
    """||dW_k||_2 for each client, over the canonical update the FL clients already produced."""
    D = np.asarray(deltas, dtype=np.float64)
    if D.ndim != 2:
        raise ValueError(f"expected a 2-D update matrix, got {D.shape}")
    return np.linalg.norm(D, axis=1)


def recent_similarity(client_ids: Sequence[str], rolling, r: int | None = None,
                      min_similarity: float = MIN_SIMILARITY) -> np.ndarray:
    """Mean of each client's eligible rolling average similarities to the other clients.

    Eligibility is the graph's own rule -- a measured rolling average at or above `min_similarity` --
    so this feature describes the relationships the graph can actually use. A pair never observed is
    NaN in the rolling layer and is skipped, not read as zero. A client with no eligible relationship
    takes NO_RELATIONSHIP.
    """
    ids = list(client_ids)
    out = np.full(len(ids), NO_RELATIONSHIP, dtype=np.float64)
    for i, cid in enumerate(ids):
        vals = []
        for j, other in enumerate(ids):
            if i == j:
                continue
            avg = rolling.rolling_average_similarity(cid, other, r)
            if avg is not None and eligible(avg, min_similarity):
                vals.append(float(avg))
        if vals:
            out[i] = float(np.mean(vals))
    return out


def trust_values(client_ids: Sequence[str], trust_records: Sequence[dict]) -> np.ndarray:
    """T_k per client, taken from the round's trust records and aligned to the client order."""
    ids = list(client_ids)
    by = {rec["client_id"]: rec for rec in trust_records}
    if sorted(by) != sorted(ids):
        raise ValueError("trust records must cover exactly the round's clients")
    out = np.zeros(len(ids), dtype=np.float64)
    for i, cid in enumerate(ids):
        rec = by[cid]
        value = rec.get("T", rec.get("T_cur"))
        if value is None:
            raise ValueError(f"no trust value recorded for {cid}")
        out[i] = float(value)
    return out


def node_features(client_ids: Sequence[str], deltas: np.ndarray, trust_records: Sequence[dict],
                  rolling, r: int | None = None, min_similarity: float = MIN_SIMILARITY) -> np.ndarray:
    """The (K, 3) node feature matrix, in the order of FEATURES.

    One row per participating client, in the given client order. No label is read, no test or
    validation data is touched, and every value is finite.
    """
    ids = list(client_ids)
    X = np.zeros((len(ids), NUM_FEATURES), dtype=np.float64)
    if np.asarray(deltas).shape[0] != len(ids):
        raise ValueError("one update row per client is required")
    X[:, 0] = trust_values(ids, trust_records)
    X[:, 1] = update_norms(deltas)
    X[:, 2] = recent_similarity(ids, rolling, r, min_similarity)
    if not np.isfinite(X).all():
        raise ValueError("node features must be finite")
    return X
