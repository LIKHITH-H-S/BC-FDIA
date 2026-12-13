"""The dynamic weighted client graph of the finalized architecture.

Built fresh every FL round from the rolling 5-round average pairwise cosine similarity produced by
`fdia.similarity.rolling`, which is the single source of truth for cosine: this module computes no
similarity of its own.

    for each client pair (i, j):   Cbar_ij = mean of the available most recent 5 rounds
    eligible                   :   Cbar_ij >= 0.30                     (inclusive, untransformed)
    per source client i        :   keep at most min(4, K - 1) eligible neighbours,
                                   ordered by descending Cbar, then by client id
    edge weight                :   Cbar_ij itself

Selection is per source client and independent: c00 choosing c03 does not make c03 choose c00. The
final edge list is the symmetric closure of those choices, because the GNN interface passes messages
along both directions; `selections` keeps the directed choices as they were made.

An unseen pair has no measured similarity. `rolling_average_matrix` marks it NaN, and NaN is not
eligible here: unseen and "measured as 0.0" are different conditions and only a measured average can
create an edge. No absolute value, rescaling or normalisation is applied, so a negative average is
simply below the threshold and therefore ineligible.

This module establishes relationships only. It computes no malicious probability, excludes no client,
classifies nothing and touches no aggregation weight.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

#: Minimum rolling average for a pair to be eligible, compared inclusively (>=).
MIN_SIMILARITY = 0.30
#: Upper bound on the neighbours any one client may keep, before the K - 1 cap.
MAX_NEIGHBOURS = 4
#: Recorded on every graph so a reader knows which similarity produced it.
SIMILARITY_SOURCE = "rolling_5_round"


def top_k_for(num_clients: int) -> int:
    """min(4, K - 1): never more neighbours than there are other clients.

    K = 1 -> 0 (no neighbour exists), K = 2 -> 1, K = 3 -> 2, K = 4 -> 3, K >= 5 -> 4.
    """
    if num_clients < 1:
        raise ValueError("client count must be at least 1")
    return max(0, min(MAX_NEIGHBOURS, num_clients - 1))


def eligible(value: float, min_similarity: float = MIN_SIMILARITY) -> bool:
    """A pair is eligible when its measured rolling average reaches the threshold.

    NaN (never observed) is not eligible, and neither is a negative average: the cosine is used as it
    is, with no absolute value and no rescaling.
    """
    v = float(value)
    return bool(np.isfinite(v) and v >= min_similarity)


@dataclass(frozen=True)
class DynamicGraph:
    """One round's client graph: the directed choices, and the symmetric edges built from them."""
    round: int
    client_ids: list[str]
    weights: np.ndarray                       # K x K rolling averages, NaN where never observed
    chosen: np.ndarray                        # K x K bool: chosen[i, j] = i selected j as a neighbour
    top_k: int
    min_similarity: float = MIN_SIMILARITY
    similarity_source: str = SIMILARITY_SOURCE
    rounds_averaged: list[int] = field(default_factory=list)

    @property
    def k(self) -> int:
        return len(self.client_ids)

    def selections(self) -> dict[str, list[tuple[str, float]]]:
        """{source: [(neighbour, weight), ...]} exactly as each client chose, best first."""
        out = {}
        for i, cid in enumerate(self.client_ids):
            picks = [(self.client_ids[j], float(self.weights[i, j]))
                     for j in np.flatnonzero(self.chosen[i])]
            out[cid] = sorted(picks, key=lambda p: (-p[1], p[0]))
        return out

    def adjacency(self) -> np.ndarray:
        """Symmetric boolean adjacency: the closure of the directed choices, zero diagonal."""
        A = self.chosen | self.chosen.T
        np.fill_diagonal(A, False)
        return A

    def undirected_edges(self) -> list[tuple[int, int, float]]:
        """[(i, j, weight)] with i < j, one entry per connected pair."""
        A = self.adjacency()
        i, j = np.where(np.triu(A, k=1))
        return [(int(a), int(b), float(self.weights[a, b])) for a, b in zip(i, j)]

    def directed_edges(self) -> list[tuple[str, str, float]]:
        """Both directions of every edge, which is what the GNN's message passing consumes."""
        out = []
        for a, b, w in self.undirected_edges():
            out.append((self.client_ids[a], self.client_ids[b], w))
            out.append((self.client_ids[b], self.client_ids[a], w))
        return out

    def degree(self) -> np.ndarray:
        return self.adjacency().sum(axis=1)

    def density(self) -> float:
        return 0.0 if self.k < 2 else float(np.triu(self.adjacency(), k=1).sum()) / (self.k * (self.k - 1) / 2)

    def as_record(self) -> dict:
        """The per-round graph record, in the shape the existing consumers already read.

        `edges` holds one entry per connected pair; the GNN's edge builder expands each into both
        directions. `selections` keeps the per-source choices that produced them.
        """
        ids = self.client_ids
        return {
            "round": self.round, "client_ids": list(ids),
            "similarity_source": self.similarity_source,
            "rounds_averaged": list(self.rounds_averaged),
            "min_similarity": self.min_similarity,
            "similarity_threshold": self.min_similarity,
            "threshold_rule": f"rolling {self.similarity_source} average >= {self.min_similarity}",
            "edge_comparison": "rolling average >= threshold",
            "top_k": self.top_k, "top_k_rule": "min(4, K - 1)",
            "fixed_similarity_threshold": None,
            "similarity_matrix": [[None if not np.isfinite(v) else float(v) for v in row]
                                  for row in self.weights],
            "self_loops": False,
            "edges": [{"source": ids[a], "target": ids[b], "weight": w}
                      for a, b, w in self.undirected_edges()],
            "selections": {src: [{"target": t, "weight": w} for t, w in picks]
                           for src, picks in self.selections().items()},
            "degree": {cid: int(d) for cid, d in zip(ids, self.degree())},
            "graph_density": self.density(),
        }


def select_neighbours(client_ids: Sequence[str], averages: np.ndarray, top_k: int,
                      min_similarity: float = MIN_SIMILARITY) -> np.ndarray:
    """Per-source top-K selection over a K x K matrix of rolling averages.

    Each client is handled independently: its eligible neighbours are ordered by descending average
    and then by client id, and at most `top_k` are kept. Fewer eligible neighbours than `top_k` means
    fewer edges; nothing is padded.
    """
    ids = list(client_ids)
    M = np.asarray(averages, dtype=np.float64)
    if M.shape != (len(ids), len(ids)):
        raise ValueError(f"expected a {len(ids)}x{len(ids)} similarity matrix, got {M.shape}")
    chosen = np.zeros((len(ids), len(ids)), dtype=bool)
    if top_k <= 0:
        return chosen
    for i in range(len(ids)):
        cands = [(j, float(M[i, j])) for j in range(len(ids))
                 if j != i and eligible(M[i, j], min_similarity)]
        cands.sort(key=lambda p: (-p[1], ids[p[0]]))      # descending similarity, then client id
        for j, _ in cands[:top_k]:
            chosen[i, j] = True
    return chosen


def build_dynamic_graph(client_ids: Sequence[str], rolling, r: int | None = None,
                        min_similarity: float = MIN_SIMILARITY) -> DynamicGraph:
    """Build this round's graph from the rolling similarity history.

    `rolling` is a `fdia.similarity.rolling.RollingSimilarity`; its `rolling_average_matrix` is the
    only similarity this function reads, so there is exactly one cosine implementation in the project.
    Call it once per round: the graph is rebuilt from whatever history exists at that point, which is
    1 round early on, up to the 5 most recent later.
    """
    ids = list(client_ids)
    M = rolling.rolling_average_matrix(ids, r)
    rnd = r if r is not None else (rolling.latest_round if rolling.latest_round is not None else 0)
    k = top_k_for(len(ids))
    return DynamicGraph(round=int(rnd), client_ids=ids, weights=M,
                        chosen=select_neighbours(ids, M, k, min_similarity), top_k=k,
                        min_similarity=min_similarity,
                        rounds_averaged=[x for x in rolling.rounds_retained
                                         if r is None or x <= r])
