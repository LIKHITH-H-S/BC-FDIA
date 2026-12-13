"""Standard FedAvg (method M1):  w_global(t+1) = sum_k [ n_k / sum_j n_j ] * w_k(t+1).

Accumulates in float64 and casts back, so results are exact to float32 rounding and independent of
client order. The aggregator receives only (client_id, n_k, state): no trust, no labels, no ground truth.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch


class AggregationError(ValueError):
    pass


@dataclass(frozen=True)
class AggregationInput:
    client_id: str
    n_samples: int
    state: "OrderedDict[str, torch.Tensor]"


@dataclass
class AggregationResult:
    state: "OrderedDict[str, torch.Tensor]"
    weights: dict[str, float]          # n_k / sum n_j over the clients actually aggregated
    participants: list[str]
    missing: list[str]


class FedAvgAggregator:
    def __init__(self, missing_client_policy: str = "error"):
        if missing_client_policy not in ("error", "renormalize"):
            raise ValueError(missing_client_policy)
        self.policy = missing_client_policy

    def aggregate(self, inputs: list[AggregationInput], expected_clients: list[str] | None = None,
                  reference=None) -> AggregationResult:
        if not inputs:
            raise AggregationError("no client states to aggregate")
        ids = [i.client_id for i in inputs]
        if len(set(ids)) != len(ids):
            raise AggregationError("duplicate client ids in aggregation input")
        missing = sorted(set(expected_clients or ids) - set(ids))
        extra = sorted(set(ids) - set(expected_clients or ids))
        if extra:
            raise AggregationError(f"unexpected clients: {extra}")
        if missing and self.policy == "error":
            raise AggregationError(f"missing client updates: {missing} (missing_client_policy=error)")
        ref = reference if reference is not None else inputs[0].state
        for i in inputs:
            if list(i.state.keys()) != list(ref.keys()):
                raise AggregationError(f"client {i.client_id}: parameter names differ from the global model")
            for k, v in i.state.items():
                if v.shape != ref[k].shape:
                    raise AggregationError(f"client {i.client_id}: shape mismatch for {k}: {tuple(v.shape)} "
                                           f"vs {tuple(ref[k].shape)}")
                if not torch.isfinite(v).all():
                    raise AggregationError(f"client {i.client_id}: non-finite values in {k}")
            if i.n_samples <= 0:
                raise AggregationError(f"client {i.client_id}: n_samples must be positive")
        total = sum(i.n_samples for i in inputs)
        weights = {i.client_id: i.n_samples / total for i in inputs}
        out = OrderedDict()
        for k, v in ref.items():
            acc = torch.zeros(v.shape, dtype=torch.float64)
            for i in sorted(inputs, key=lambda z: z.client_id):
                acc += weights[i.client_id] * i.state[k].to(torch.float64)
            out[k] = acc.to(v.dtype)
        return AggregationResult(out, weights, sorted(ids), missing)


def weighted_aggregate(before, ordered_states: list, weights: dict[str, float], fallback: bool) -> AggregationResult:
    """Trust-aware aggregation (P5): W = sum_k lambda_k w_k with lambda_k = a_k / sum_j a_j, accumulated in float64
    in the server's canonical client order. Because every client starts from the same W(r-1), this equals
    W(r-1) + sum_k lambda_k Delta_k. fallback=True keeps W(r-1) unchanged (all excluded / sum a_k <= epsilon)."""
    ids = [cid for cid, _ in ordered_states]
    if fallback:
        out = OrderedDict((k, v.clone()) for k, v in before.items())
        return AggregationResult(out, {cid: 0.0 for cid in ids}, [], [])
    total = sum(weights[cid] for cid in ids)
    lam = {cid: weights[cid] / total for cid in ids}
    out = OrderedDict()
    for k, v in before.items():
        acc = torch.zeros(v.shape, dtype=torch.float64)
        for cid, st in ordered_states:
            if lam[cid] != 0.0:
                acc += lam[cid] * st[k].to(torch.float64)
        out[k] = acc.to(v.dtype)
    return AggregationResult(out, lam, sorted(cid for cid in ids if lam[cid] > 0), [])
