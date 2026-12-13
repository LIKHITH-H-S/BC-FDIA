"""Per-round client similarity graph (approved specification, Area 5).

Similarity     : s_ij = cos(Δ_i, Δ_j) on the update vectors received by the server, clipped to [-1, 1]
                 against rounding. Zero-norm update: its similarity to every client is defined as 0
                 (no direction, so no evidence of alignment); the diagonal of a zero-norm client is 0, of any
                 other client 1. The diagonal is persisted for completeness but never used below.
Distribution   : only the K(K-1)/2 off-diagonal pairs i < j enter the threshold; self-similarities are excluded.
Threshold      : theta_sim = median(pairs) + kappa * MAD(pairs), with the RAW MAD = median |s - median(pairs)|
                 (no 1.4826 consistency factor) and kappa = 3 (main); kappa in {2.5, 3.0, 3.5} for sensitivity.
                 [CHANGE] approved after P3: earlier code multiplied MAD by 1.4826.
Zero MAD       : no special case: theta_sim = median, so pairs at or above the median similarity become edges;
                 the density, persistence, synchronized-trust and gate checks still apply.
Clipping       : theta_sim is not clipped. A value above 1 simply yields no edges; it cannot fall below -1.
Edges          : undirected (i, j), i < j, when s_ij >= theta_sim; weight s_ij. No self-loops in the
                 coordination graph; `self_loops` is recorded as false so a later GNN can add them explicitly.
Density        : graph_density = |E| / (K(K-1)/2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cosine_matrix(deltas: np.ndarray) -> np.ndarray:
    D = np.asarray(deltas, dtype=np.float64)
    norms = np.linalg.norm(D, axis=1)
    nz = norms > 0
    U = np.zeros_like(D)
    U[nz] = D[nz] / norms[nz, None]
    S = np.clip(U @ U.T, -1.0, 1.0)
    np.fill_diagonal(S, np.where(nz, 1.0, 0.0))
    return S


def pair_values(S: np.ndarray) -> np.ndarray:
    return S[np.triu_indices(S.shape[0], k=1)]


@dataclass(frozen=True)
class SimilarityGraph:
    S: np.ndarray                 # K x K cosine similarities
    A: np.ndarray                 # K x K bool adjacency, zero diagonal
    theta: float
    median: float
    mad: float
    kappa: float

    @property
    def k(self) -> int:
        return self.S.shape[0]

    def degree(self) -> np.ndarray:
        return self.A.sum(axis=1)

    def edges(self) -> list[tuple[int, int, float]]:
        i, j = np.where(np.triu(self.A, k=1))
        return [(int(a), int(b), float(self.S[a, b])) for a, b in zip(i, j)]

    def density(self) -> float:
        k = self.k
        return 0.0 if k < 2 else float(np.triu(self.A, k=1).sum()) / (k * (k - 1) / 2)


def relative_threshold(S: np.ndarray, kappa: float) -> tuple[float, float, float]:
    """theta = median + kappa * MAD over the off-diagonal pairs i < j (raw MAD)."""
    vals = pair_values(S)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    return med + kappa * mad, med, mad


def build_graph(deltas: np.ndarray, kappa: float,
                fixed_threshold: float | None = None) -> SimilarityGraph:
    """Pairwise cosine similarity of the client model updates, then an edge wherever the pair passes the
    threshold.

    Two threshold rules, and only one of them is ever used in a given run:

    * `fixed_threshold is None` (the research default, unchanged): the approved calibrated rule
      ``theta = median + kappa * MAD`` over the off-diagonal pairs, with an edge where ``S >= theta``.
      This is what every stored P5 run and the P4 GNN training used.
    * `fixed_threshold` given (the primary demonstration): that absolute value is the threshold, and an edge
      is created only where the similarity is **strictly greater** than it, ``S > theta``.

    The comparison genuinely differs between the two (``>=`` against ``>``), so it is recorded rather than
    assumed: the fixed rule is specified as "strictly greater than", while the calibrated rule has always
    been inclusive and is left exactly as it was.
    """
    S = cosine_matrix(deltas)
    k = S.shape[0]
    if k < 2:
        return SimilarityGraph(S, np.zeros((k, k), bool), float("inf"), float("nan"), float("nan"), kappa)
    if fixed_threshold is None:
        theta, med, mad = relative_threshold(S, kappa)
        A = S >= theta
    else:
        theta = float(fixed_threshold)
        vals = pair_values(S)
        med, mad = float(np.median(vals)), float(np.median(np.abs(vals - np.median(vals))))
        A = S > theta                       # strictly greater, as the fixed rule specifies
    np.fill_diagonal(A, False)
    A = A & A.T
    return SimilarityGraph(S, A, theta, med, mad, kappa)
