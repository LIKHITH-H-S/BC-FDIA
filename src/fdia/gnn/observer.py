"""GNN round hook: runs after trust and coordination and BEFORE aggregation, using round-r inputs only.

GNNFeatureObserver records the 12 features and the P3 graph per round (for building datasets).
GNNInferenceObserver additionally applies frozen M7/M8 models (scaler + weights + p_thr) and logs p_k.
In P4 the predictions are logged only; they do not change aggregation and are not fed back to trust or coordination.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..io.writer import write_json
from ..ordering import server_view
from .features import FEATURES, graph_edges, node_features, variant_features


class GNNFeatureObserver:
    histories: dict = {}

    def __init__(self, run_id: str, trust_observer, coordination_observer, epsilon: float):
        self.run_id, self.trust, self.coord, self.eps = run_id, trust_observer, coordination_observer, epsilon
        self.samples: list[dict] = []

    def on_round_state(self, st) -> None:
        m5r, crr = self.trust.histories["M5"].rounds, self.coord.coordination_rounds
        if not m5r or not crr or m5r[-1]["round"] != st.round or crr[-1]["round"] != st.round:
            raise RuntimeError("GNN must run after trust and coordination of the same round")
        m5, crd = m5r[-1], crr[-1]
        ids, D = server_view(st)
        if [c["client_id"] for c in m5["clients"]] != ids:
            raise RuntimeError("GNN, trust and coordination must use the same client order")
        X = node_features(ids, D, m5["clients"], crd["client_indicators"], self.eps,
                          getattr(st, "reference_delta", None))
        ei, ew = graph_edges(self.coord.graphs[-1], ids)
        self.samples.append({"round": st.round, "client_ids": ids, "x": X, "edge_index": ei, "edge_weight": ew})
        self._after(self.samples[-1])

    def _after(self, sample: dict) -> None:
        pass

    def write(self, out_dir: Path) -> dict:
        return {}


class GNNInferenceObserver(GNNFeatureObserver):
    def __init__(self, run_id, trust_observer, coordination_observer, epsilon, models: dict):
        super().__init__(run_id, trust_observer, coordination_observer, epsilon)
        self.models = models            # {"M7": (model, scaler, thresholds dict), "M8": ...}
        self.predictions: list[dict] = []

    def _after(self, s: dict) -> None:
        rec = {"round": s["round"], "clients": {c: {} for c in s["client_ids"]}}
        for v, (model, scaler, th) in self.models.items():
            x = torch.from_numpy(scaler.transform(variant_features(s["x"], v)))
            p = model.proba(x, torch.from_numpy(s["edge_index"]), torch.from_numpy(s["edge_weight"])).numpy()
            for c, pk in zip(s["client_ids"], p):
                rec["clients"][c][v] = {"p_malicious": float(pk), "above_p_thr": bool(pk >= th["p_thr"]),
                                        "suspicious": bool(th["p_susp"] <= pk < th["p_thr"])}
        self.predictions.append(rec)

    def write(self, out_dir: Path) -> dict:
        p = Path(out_dir)
        return {
            "gnn_predictions": write_json(p / "gnn_predictions.json", {
                "run_id": self.run_id, "note": "logged only in P4; aggregation is unchanged",
                "variants": {v: {"p_thr": t["p_thr"], "p_susp": t["p_susp"]} for v, (_, _, t) in self.models.items()},
                "rounds": self.predictions}),
            "graph_features": write_json(p / "graph_features.json", {
                "run_id": self.run_id, "features": FEATURES, "m7_coordination_features": "zeroed at inference",
                "rounds": [{"round": s["round"], "client_ids": s["client_ids"], "x_raw": s["x"].tolist(),
                            "edge_index": s["edge_index"].tolist(), "edge_weight": s["edge_weight"].tolist()}
                           for s in self.samples]})}
