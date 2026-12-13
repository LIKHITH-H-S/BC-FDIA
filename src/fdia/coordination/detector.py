"""CoordinationDetector and the M6 decision (observer only in P3; FedAvg unchanged).

Per round r the detector receives client ids, update vectors Δ_k and the P2 M5 trust records of the same round
(robust z and the M5 exclusion decision). It never receives labels, attacker ids, records or GNN outputs, and it
writes nothing back into trust: reliability and every P2 field stay exactly as P2 computed them.

Client indicators (all Boolean, persisted per client per round; later GNN node features 9-12):
    coord_1  client-level : 1 + deg(i) >= m                                   (group membership)
    coord_2  group-level  : member of an accepted dense group (rho >= theta_rho after peeling)
    coord_3  group-level  : member of a dense group with persistence P(C) >= pi
    coord_4  group-level  : member of a dense group with synchronized trust
    gate     group-level  : member of a dense group passing the deviation gate (z_D >= 3, size <= 50%)
    coordinated           : coord_1 and coord_2 and coord_3 and coord_4 and gate
M6 exclusion = M5 exclusion or coordinated.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..config import CoordinationCfg
from .conditions import deviation_gate, persistence, synchronized
from .graph import SimilarityGraph, build_graph
from ..similarity.graph import build_dynamic_graph
from .group_size import min_group_size
from .peeling import density, find_dense_groups, qualifying


class CoordinationDetector:
    def __init__(self, cfg: CoordinationCfg, k: int, seed: int, theta_rho: float, pi: float,
                 kappa: float | None = None, fixed_similarity_threshold: float | None = None,
                 rolling=None):
        self.cfg, self.k, self.seed = cfg, k, seed
        self.theta_rho, self.pi = theta_rho, pi
        self.kappa = cfg.kappa if kappa is None else kappa
        # None -> the approved calibrated rule (median + kappa*MAD, inclusive). A value -> that absolute
        # threshold with a strictly-greater comparison. Both belong to the earlier architecture and are
        # kept only so the stored experiment matrix still reproduces.
        self.fixed_similarity_threshold = fixed_similarity_threshold
        # The finalized architecture's graph. Given a RollingSimilarity, every round's graph is built by
        # `build_dynamic_graph` from the rolling 5-round averages, and neither threshold rule above runs.
        self.rolling = rolling
        self.m = min_group_size(k, cfg)
        self.W = cfg.persistence_window
        self._adjs: deque = deque(maxlen=self.W)
        self._zs: deque = deque(maxlen=self.W)
        self._ids: list[str] | None = None

    def observe(self, r: int, client_ids: list[str], deltas: np.ndarray, m5_records: list[dict], reference=None):
        if self._ids is None:
            self._ids = list(client_ids)
        if list(client_ids) != self._ids:
            raise ValueError("client set/order must be stable across rounds")
        if [rec["client_id"] for rec in m5_records] != list(client_ids):
            raise ValueError("M5 trust records must be aligned with the client ids")
        c = self.cfg
        dyn = None
        if self.rolling is not None:
            dyn = build_dynamic_graph(list(client_ids), self.rolling, r)
            g = SimilarityGraph(S=np.nan_to_num(dyn.weights, nan=0.0), A=dyn.adjacency(),
                                theta=dyn.min_similarity, median=float("nan"), mad=float("nan"),
                                kappa=float("nan"))
        else:
            g = build_graph(deltas, self.kappa, self.fixed_similarity_threshold)
        z = np.array([rec["z"] for rec in m5_records], dtype=np.float64)
        self._adjs.append(g.A)
        self._zs.append((r, z))
        qual = qualifying(g.A, self.m)
        peel = find_dense_groups(g, self.m, self.theta_rho)
        groups, ind = [], {cid: {"coord_1": bool(qual[i]), "coord_2": False, "coord_3": False, "coord_4": False,
                                 "gate": False, "coordinated": False, "group_id": None}
                           for i, cid in enumerate(client_ids)}
        window_adjs = list(self._adjs)
        window_adjs = [None] * (self.W - len(window_adjs)) + window_adjs
        for n, C in enumerate(peel.groups):
            gid = f"r{r:03d}-g{n}"
            p_rounds, p_frac = persistence(C, window_adjs, self.theta_rho, self.W)
            sync = synchronized(C, list(self._zs), c.sync_subsets, c.sync_quantile, self.seed)
            gate = deviation_gate(C, np.asarray(deltas, np.float64), c.gate_mad_scale, c.gate_epsilon, c.gate_z,
                                  c.max_group_share, reference)
            cond = {"coord_1": all(bool(qual[i]) for i in C), "coord_2": True,
                    "coord_3": p_frac >= self.pi - 1e-12, "coord_4": sync["holds"]}
            coordinated = all(cond.values()) and gate["passes"]
            met = sum(cond.values())
            groups.append({
                "group_id": gid, "members": [client_ids[i] for i in C], "size": len(C),
                "density": density(C, g.A), "density_threshold": self.theta_rho,
                "group_mean_z": gate["group_mean_z"], "gate_z_threshold": c.gate_z, "size_ok": gate["size_ok"],
                "member_z_std": sync["member_z_std"], "sync_threshold": sync["sync_threshold"],
                "sync_rounds_evaluated": sync["evaluated_rounds"],
                "persistence": p_rounds, "persistence_fraction": p_frac, "persistence_window": self.W,
                "persistence_pi": self.pi, **cond, "coordination_gate": gate["passes"],
                "conditions_met": met, "coordinated": coordinated,
                "status": "coordinated" if coordinated else ("suspicious_group" if met >= 2 else "candidate")})
            for i in C:
                ind[client_ids[i]].update(coord_2=True, coord_3=cond["coord_3"], coord_4=cond["coord_4"],
                                          gate=gate["passes"], coordinated=coordinated, group_id=gid)
        for rec in m5_records:
            x = ind[rec["client_id"]]
            reasons = [rec["exclusion_reason"]] if rec.get("exclusion_reason") else []
            if x["coordinated"]:
                reasons.append("coordinated")
            x.update(m5_excluded=rec.get("excluded"), excluded=bool(reasons) if rec.get("excluded") is not None
                     else x["coordinated"], exclusion_reason="+".join(reasons) if reasons else None)
        if dyn is not None:
            # The finalized architecture's record: rolling-average weights, the 0.30 inclusive
            # eligibility and the per-source top-K. Neither old threshold rule contributed to it.
            graph = dyn.as_record()
            graph["kappa"] = None
        else:
            graph = self._legacy_graph_record(r, client_ids, g)
        record = self._record(r, g, graph, peel, groups, ind)
        return record, graph

    def _legacy_graph_record(self, r, client_ids, g):
        """The earlier architecture's record, produced only when no rolling history is supplied."""
        fixed = self.fixed_similarity_threshold
        return {"round": r, "client_ids": list(client_ids), "kappa": self.kappa,
                 "similarity_threshold": g.theta, "similarity_median": g.median, "similarity_mad": g.mad,
                 # the rule actually applied, recorded rather than assumed by whatever reads this
                 "threshold_rule": ("fixed" if fixed is not None else "median + kappa * MAD (raw MAD)"),
                 "edge_comparison": ("similarity > threshold" if fixed is not None
                                     else "similarity >= threshold"),
                 "fixed_similarity_threshold": fixed,
                 "similarity_matrix": g.S.tolist(), "self_loops": False,
                 "edges": [{"source": client_ids[a], "target": client_ids[b], "weight": w} for a, b, w in g.edges()],
                "degree": {cid: int(d) for cid, d in zip(client_ids, g.degree())},
                "graph_density": g.density()}

    def _record(self, r, g, graph, peel, groups, ind):
        client_ids = graph["client_ids"]
        return {"method": "M6", "round": r, "similarity_threshold": graph["similarity_threshold"],
                  "kappa": self.kappa,
                  "group_size_min": self.m, "density_threshold": self.theta_rho, "persistence_window": self.W,
                  "persistence_pi": self.pi, "n_edges": len(graph["edges"]), "graph_density": graph["graph_density"],
                  "candidate_components": peel.candidates_examined, "dense_groups": len(groups),
                  "coordinated_groups": sum(gr["coordinated"] for gr in groups),
                  "groups": groups, "client_indicators": ind, "peel_log": [
                      {"removed": client_ids[e["removed"]], "from": [client_ids[i] for i in e["from"]],
                       "density_before": e["density_before"]} for e in peel.peel_log]}
