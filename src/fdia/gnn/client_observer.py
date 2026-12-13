"""Round hooks for the finalized architecture's client-level GNN (3 features).

`ClientFeatureObserver` records, per round, the three node features, the Step 3 dynamic graph's edges
and the client order. `ClientInferenceObserver` additionally applies a trained 3-feature model and logs
P(malicious) per client.

Both read only what the server already has for that round: the trust record (Step 1 voltage trust), the
canonical updates, and the rolling similarity history (Step 2). Neither reads a label, a ground-truth
source, the validation split or the test split. The graph comes from the coordination observer's
per-round record, which on this path is the Step 3 dynamic graph.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..io.writer import write_json
from ..ordering import server_view
from .client_features import FEATURES, NUM_FEATURES, node_features
from .features import graph_edges


class ClientFeatureObserver:
    histories: dict = {}

    def __init__(self, run_id: str, trust_observer, coordination_observer, rolling, trust_method: str = "M5"):
        self.run_id = run_id
        self.trust, self.coord, self.rolling = trust_observer, coordination_observer, rolling
        self.trust_method = trust_method
        self.samples: list[dict] = []

    def on_round_state(self, st) -> None:
        hist = self.trust.histories[self.trust_method].rounds
        if not hist or hist[-1]["round"] != st.round:
            raise RuntimeError("the trust observer must run before the client GNN observer")
        if self.rolling.latest_round != st.round:
            raise RuntimeError("the similarity observer must run before the client GNN observer")
        graph = self.coord.graphs[-1]
        if graph["round"] != st.round:
            raise RuntimeError("the graph observer must run before the client GNN observer")
        ids, D = server_view(st)
        if [c["client_id"] for c in hist[-1]["clients"]] != ids:
            raise RuntimeError("trust records and the server view must use the same client order")
        X = node_features(ids, D, hist[-1]["clients"], self.rolling, st.round)
        ei, ew = graph_edges(graph, ids)
        self.samples.append({"round": st.round, "client_ids": ids, "x": X,
                             "edge_index": ei, "edge_weight": ew})
        self._after(self.samples[-1])

    def _after(self, sample: dict) -> None:
        pass

    def write(self, out_dir: Path) -> dict:
        return {}


class ClientInferenceObserver(ClientFeatureObserver):
    """Applies one trained 3-feature model and logs a malicious probability per client."""

    def __init__(self, run_id, trust_observer, coordination_observer, rolling, model, scaler, thresholds,
                 trust_method: str = "M5", variant: str = "proposed"):
        super().__init__(run_id, trust_observer, coordination_observer, rolling, trust_method)
        self.model, self.scaler, self.th, self.variant = model, scaler, thresholds, variant
        self.predictions: list[dict] = []

    def _after(self, s: dict) -> None:
        x = torch.from_numpy(self.scaler.transform(s["x"]))
        p = self.model.proba(x, torch.from_numpy(s["edge_index"]),
                             torch.from_numpy(s["edge_weight"])).numpy()
        self.predictions.append({
            "round": s["round"],
            "clients": {c: {self.variant: {"p_malicious": float(pk),
                                           "above_p_thr": bool(pk >= self.th["p_thr"]),
                                           "suspicious": bool(self.th["p_susp"] <= pk < self.th["p_thr"])}}
                        for c, pk in zip(s["client_ids"], p)}})

    def write(self, out_dir: Path) -> dict:
        p = Path(out_dir)
        return {"gnn_predictions": write_json(p / "gnn_predictions.json", {
            "run_id": self.run_id, "features": list(FEATURES), "num_node_features": NUM_FEATURES,
            "variant": self.variant, "p_thr": self.th["p_thr"], "p_susp": self.th["p_susp"],
            "note": "client-level malicious probability; aggregation is unchanged in this step",
            "rounds": self.predictions})}

    def client_probabilities(self, r: int | None = None) -> dict[str, float]:
        """{client_id: P(malicious)} for one round, defaulting to the most recent."""
        if not self.predictions:
            return {}
        rec = self.predictions[-1] if r is None else next(
            (x for x in self.predictions if x["round"] == r), None)
        if rec is None:
            return {}
        return {c: v[self.variant]["p_malicious"] for c, v in rec["clients"].items()}
