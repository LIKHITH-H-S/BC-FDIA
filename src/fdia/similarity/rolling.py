"""Pairwise cosine similarity of client model updates and its 5-round rolling history.

    C_ij^(r) = <dW_i^(r), dW_j^(r)> / (||dW_i^(r)|| * ||dW_j^(r)||)

computed over the unique pairs i < j of the round's client set, kept for the most recent 5 completed
rounds, and averaged over however many of those rounds actually exist.

The updates are the ones the FL clients already produce: dW_k = W_k - W_t, read from the server's
canonical view of the round. This module does not compute them, does not alter them and does not copy
them beyond the arithmetic below.

What this module deliberately does not do, because it belongs to later steps: no similarity threshold
of any kind (no 0.8, no median + 3*MAD), no top-K neighbour selection, no edge, no adjacency, no
malicious/honest decision. Its only output is a similarity and an average of similarities.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from typing import Iterable, Sequence

import numpy as np

#: Rounds of history retained per client pair.
WINDOW = 5

#: Cosine similarity reported when either update has zero norm. A zero update has no direction, so no
#: angle to another update exists; 0.0 is returned rather than NaN or infinity, and it is a reported
#: value, not a fabricated similarity between clients that were never compared.
ZERO_NORM_SIMILARITY = 0.0


def pair_key(a: str, b: str) -> tuple[str, str]:
    """Deterministic key for an unordered client pair: (i, j) with i < j by client id.

    `pair_key(x, y) == pair_key(y, x)`, so a pair is stored once and never twice under (j, i).
    """
    if a == b:
        raise ValueError(f"a client cannot be paired with itself: {a}")
    return (a, b) if a < b else (b, a)


def cosine_similarity(u: Sequence[float] | np.ndarray, v: Sequence[float] | np.ndarray) -> float:
    """Cosine of two update vectors, in float64, clipped to [-1, 1].

    Either vector having zero norm gives ZERO_NORM_SIMILARITY; the result is always finite.
    """
    a = np.asarray(u, dtype=np.float64).ravel()
    b = np.asarray(v, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"update vectors differ in length: {a.shape} vs {b.shape}")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0 or not (np.isfinite(na) and np.isfinite(nb)):
        return ZERO_NORM_SIMILARITY
    return float(np.clip(float(np.dot(a, b)) / (na * nb), -1.0, 1.0))


def pairwise_similarities(client_ids: Sequence[str], deltas: np.ndarray) -> "OrderedDict[tuple[str, str], float]":
    """{(i, j): C_ij} over the unique pairs i < j, in deterministic pair order.

    K = 1 yields an empty mapping, K = 2 exactly one pair, and K clients K(K-1)/2 pairs, for any K the
    project supports. The input array is read only; it is never written to or reordered in place.
    """
    ids = list(client_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate client ids")
    D = np.asarray(deltas, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != len(ids):
        raise ValueError(f"expected one update row per client, got {D.shape} for {len(ids)} clients")
    norms = np.linalg.norm(D, axis=1)
    out: "OrderedDict[tuple[str, str], float]" = OrderedDict()
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if norms[a] == 0.0 or norms[b] == 0.0:
                sim = ZERO_NORM_SIMILARITY
            else:
                sim = float(np.clip(float(D[a] @ D[b]) / float(norms[a] * norms[b]), -1.0, 1.0))
            out[pair_key(ids[a], ids[b])] = sim
    return OrderedDict(sorted(out.items()))


class RollingSimilarity:
    """The last `window` completed rounds of pairwise cosine similarity.

        round 1..5   -> rounds 1-5 retained
        round 6      -> round 1 dropped, rounds 2-6 retained
        round 7      -> round 2 dropped, rounds 3-7 retained

    A pair that has never been observed has no average: `rolling_average_similarity` returns None for
    it rather than a stand-in value, so a missing pair can never be mistaken for a measured one.
    """

    def __init__(self, window: int = WINDOW):
        if window < 1:
            raise ValueError("window must be at least 1")
        self.window = int(window)
        self._rounds: "deque[int]" = deque(maxlen=self.window)
        self._by_round: "OrderedDict[int, OrderedDict[tuple[str, str], float]]" = OrderedDict()

    # ---------------------------------------------------------------- recording
    def observe(self, r: int, client_ids: Sequence[str],
                deltas: np.ndarray) -> "OrderedDict[tuple[str, str], float]":
        """Compute and store this round's similarities. Returns them, in deterministic pair order."""
        sims = pairwise_similarities(client_ids, deltas)
        self.record(r, sims)
        return sims

    def record(self, r: int, sims: "OrderedDict[tuple[str, str], float]") -> None:
        """Store an already-computed round, evicting the oldest once the window is full."""
        if r in self._by_round:
            raise ValueError(f"round {r} has already been recorded")
        if self._rounds and r <= self._rounds[-1]:
            raise ValueError(f"round {r} is not after the last recorded round {self._rounds[-1]}")
        evicted = self._rounds[0] if len(self._rounds) == self._rounds.maxlen else None
        self._rounds.append(r)
        if evicted is not None:
            self._by_round.pop(evicted, None)
        self._by_round[r] = OrderedDict(sims)

    # ---------------------------------------------------------------- reading
    @property
    def rounds_retained(self) -> list[int]:
        """The rounds currently held, oldest first; at most `window` of them."""
        return list(self._rounds)

    @property
    def latest_round(self) -> int | None:
        return self._rounds[-1] if self._rounds else None

    def current_pairwise_similarity(self, r: int | None = None) -> "OrderedDict[tuple[str, str], float]":
        """This round's similarities, {(i, j): C_ij}. Defaults to the most recent recorded round.

        An empty mapping is returned for a round that is not retained, which is also the correct answer
        for K = 1, where there are no pairs at all.
        """
        key = self.latest_round if r is None else int(r)
        return OrderedDict(self._by_round.get(key, OrderedDict()))

    def history(self, i: str, j: str, r: int | None = None) -> list[tuple[int, float]]:
        """[(round, C_ij)] for one pair over the retained window, oldest first, rounds <= r only."""
        key = pair_key(i, j)
        upto = self.latest_round if r is None else int(r)
        return [(rr, self._by_round[rr][key]) for rr in self._rounds
                if rr <= (upto if upto is not None else -1) and key in self._by_round[rr]]

    def rolling_average_similarity(self, i: str, j: str, r: int | None = None) -> float | None:
        """Mean of the available retained similarities for one pair, over at most `window` rounds.

        Averages whatever is there: two recorded rounds average two values, five average five. It does
        not wait for a full window. A pair with nothing recorded returns None.
        """
        vals = [s for _, s in self.history(i, j, r)]
        return float(np.mean(vals)) if vals else None

    def rolling_average_pairs(self, r: int | None = None) -> "OrderedDict[tuple[str, str], float]":
        """{(i, j): mean C_ij} over every pair seen in the retained window, in deterministic order."""
        upto = self.latest_round if r is None else int(r)
        keys = sorted({k for rr in self._rounds if rr <= (upto if upto is not None else -1)
                       for k in self._by_round[rr]})
        out: "OrderedDict[tuple[str, str], float]" = OrderedDict()
        for a, b in keys:
            avg = self.rolling_average_similarity(a, b, upto)
            if avg is not None:
                out[(a, b)] = avg
        return out

    def rolling_average_matrix(self, client_ids: Sequence[str], r: int | None = None) -> np.ndarray:
        """Symmetric K x K matrix of rolling averages for the given clients, NaN where a pair is unseen.

        Provided for the graph builder of the next step, which needs the averages aligned to its client
        order. The diagonal is NaN: a client is not its own neighbour, and filling it with 1.0 would
        invite it to be treated as one. NaN marks "no measured value", never a similarity of zero.
        """
        ids = list(client_ids)
        M = np.full((len(ids), len(ids)), np.nan, dtype=np.float64)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                avg = self.rolling_average_similarity(ids[a], ids[b], r)
                if avg is not None:
                    M[a, b] = M[b, a] = avg
        return M

    def as_records(self) -> list[dict]:
        """The retained window, flattened for storage or inspection."""
        return [{"round": rr, "pairs": [{"client_i": a, "client_j": b, "similarity": s}
                                        for (a, b), s in self._by_round[rr].items()]}
                for rr in self._rounds]


class SimilarityObserver:
    """Round hook that feeds the rolling history from the server's canonical view of the updates.

    It only reads and records. It builds no graph, applies no threshold and changes nothing in the
    round: the updates it is handed are the ones the clients already produced.
    """

    def __init__(self, run_id: str, window: int = WINDOW):
        self.run_id = run_id
        self.rolling = RollingSimilarity(window)

    def on_round(self, r: int, client_ids: Sequence[str], deltas: np.ndarray) -> None:
        self.rolling.observe(r, list(client_ids), deltas)

    def on_round_state(self, st) -> None:
        from ..ordering import server_view
        ids, D = server_view(st)
        self.on_round(st.round, ids, D)

    def summary(self) -> dict:
        return {"run_id": self.run_id, "window": self.rolling.window,
                "rounds_retained": self.rolling.rounds_retained,
                "rounds": self.rolling.as_records()}


def average_of(values: Iterable[float]) -> float:
    """Mean of the given similarities, in float64. Raises on an empty sequence rather than guessing."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("no similarities to average")
    return float(np.mean(vals))
