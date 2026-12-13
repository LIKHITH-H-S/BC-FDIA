"""Federated server: broadcast, collect, score, decide, aggregate.

Round order (approved spec, Area 3 / audit "directed pipeline"):
  1 local training  2 collect updates  3 trust  4 coordination  5 GNN features  6 GNN inference
  7 exclusions/weights (decider)  8 aggregation  9 next global model.
Steps 3-6 are the pre-aggregation hooks; step 7 is the optional decider. Both see the received updates and the
UNCHANGED global model of round r-1, so every update is scored before it can influence the aggregate it is
scored for. Without a decider the server applies plain FedAvg (P1-P4 behaviour, unchanged).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .aggregation import AggregationInput, AggregationResult, FedAvgAggregator, weighted_aggregate
from .client import Client, ClientUpdate
from .model import GlobalModel


@dataclass
class RoundState:
    round: int
    global_before: dict
    updates: list[ClientUpdate]
    aggregation: AggregationResult
    global_after: dict
    seconds: float
    canonical: Optional[tuple] = None          # (client_ids, deltas) in the server's content-defined order (P5)
    reference_delta: Any = None               # server reference update (majority mode only)
    decision: Any = None                      # decider output (P5)
    extras: dict = field(default_factory=dict)


class FederatedServer:
    def __init__(self, global_model: GlobalModel, aggregator: FedAvgAggregator, client_ids: list[str],
                 decider: Optional[Callable] = None):
        self.global_model = global_model
        self.aggregator = aggregator
        self.client_ids = list(client_ids)
        self.decider = decider

    def run_round(self, r: int, clients: list[Client], train_seed: int, pre_aggregation=()) -> RoundState:
        t0 = time.perf_counter()
        before = self.global_model.state()
        updates = []
        for c in sorted(clients, key=lambda c: c.client_id):
            # each client gets its own copy of the global parameters (broadcast)
            updates.append(c.local_update(self.global_model.state(), self.global_model.module, r, train_seed))
        pending = RoundState(r, before, updates, None, None, 0.0)
        for hook in pre_aggregation:
            hook(pending)
        if self.decider is None:
            agg = self.aggregator.aggregate(
                [AggregationInput(u.client_id, u.n_samples, u.state) for u in updates],
                expected_clients=self.client_ids, reference=before)
        else:
            dec = self.decider(pending)               # scores of round r -> weights of round r
            pending.decision = dec
            by_id = {u.client_id: u for u in updates}
            agg = weighted_aggregate(before, [(cid, by_id[cid].state) for cid in dec.order], dec.weights,
                                     dec.fallback)
        self.global_model.load(agg.state)
        return RoundState(r, before, updates, agg, self.global_model.state(), time.perf_counter() - t0,
                          pending.canonical, pending.reference_delta, pending.decision, pending.extras)
