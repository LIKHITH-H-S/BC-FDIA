"""Step 7 of the round: exclusion set and aggregation weights from round-r scores (no ground truth).

Reads, for round r only: the trust records of the round (TrustObserver), the coordination record of the round
(CoordinationObserver), the GNN probabilities of the round (GNNInferenceObserver) and n_k. It asserts that each of
these was produced for round r, i.e. before aggregation of round r. It never sees labels, attacker ids, records or
evaluation output, and it never writes back into trust, coordination or the GNN.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ordering import server_view
from .methods import MethodSpec


@dataclass
class Decision:
    round: int
    method: str
    order: list[str]
    weights: dict[str, float]           # a_k (unnormalised)
    normalised: dict[str, float]        # a_k / sum a_j (0 for excluded), all 0 on fallback
    fallback: bool
    clients: list[dict] = field(default_factory=list)
    groups: list[dict] = field(default_factory=list)
    similarity_threshold: float | None = None


class Decider:
    def __init__(self, spec: MethodSpec, trust_obs=None, coord_obs=None, gnn_obs=None, p_thr: float | None = None,
                 p_susp: float | None = None, cap_factor: float = 2.0, epsilon: float = 1e-12,
                 proposed: bool = False, trust_only: bool = False):
        if spec.needs_trust and trust_obs is None:
            raise ValueError(f"{spec.name} needs the trust observer")
        if spec.needs_coordination_observer and coord_obs is None:
            raise ValueError(f"{spec.name} needs the coordination observer")
        if spec.gnn and (gnn_obs is None or p_thr is None):
            raise ValueError(f"{spec.name} needs GNN inference and p_thr")
        self.spec, self.t, self.c, self.g = spec, trust_obs, coord_obs, gnn_obs
        self.p_thr, self.p_susp, self.cap, self.eps = p_thr, p_susp, cap_factor, epsilon
        # The finalized architecture's live Proposed path: S_k = T_k * (1 - P_k), alpha_k = S_k / sum S_j.
        # No data-size weighting, no cap, no exclusion and no trust threshold take part in the weight.
        self.proposed = proposed
        # FedAvg + Trust: alpha_k = T_k / sum_j T_j. Voltage trust only -- no GNN probability, no graph,
        # no exclusion, no cap, no sample count. It exists to isolate what trust weighting alone buys.
        self.trust_only = trust_only
        if proposed and trust_only:
            raise ValueError("a decider is either the Proposed rule or FedAvg + Trust, not both")
        self.log: list[Decision] = []

    def _round_records(self, r: int, name: str) -> dict:
        rd = self.t.histories[name].rounds[-1]
        if rd["round"] != r:
            raise RuntimeError(f"trust {name} has not scored round {r} before the decision")
        return {c["client_id"]: c for c in rd["clients"]}

    def __call__(self, st) -> Decision:
        if self.proposed:
            return self._proposed(st)
        if self.trust_only:
            return self._trust_only(st)
        s, r = self.spec, st.round
        trec = self._round_records(r, s.trust) if s.trust else {}       # round-r scores must already exist
        m5 = self._round_records(r, "M5") if (s.variance_from_m5 or s.trust == "M5") else {}
        ids, _ = server_view(st)
        n = {u.client_id: u.n_samples for u in st.updates}
        med_n = float(np.median([n[c] for c in ids]))
        crd = None
        if s.needs_coordination_observer:
            crd = self.c.coordination_rounds[-1]
            if crd["round"] != r:
                raise RuntimeError(f"coordination has not scored round {r} before the decision")
        pred = None
        if s.gnn:
            pred = self.g.predictions[-1]
            if pred["round"] != r:
                raise RuntimeError(f"GNN has not scored round {r} before the decision")
        rows, a = [], {}
        for cid in ids:
            reasons, susp = [], False
            rec = trec.get(cid)
            if s.signal == "one":
                trust = 1.0
            else:
                trust = float(rec[s.signal])
            if s.trust in ("M3", "M4", "M5"):
                if rec["exclusion_reason"]:
                    reasons += rec["exclusion_reason"].split("+")
                susp |= bool(rec["suspicious"])
            if s.variance_from_m5 and m5[cid]["variance_excluded"]:
                reasons.append("variance_above_tau_var")
            ind = crd["client_indicators"][cid] if crd else None
            if s.coordination and ind["coordinated"]:
                reasons.append("coordinated")
            if s.coordination and ind["group_id"]:
                grp = next(g for g in crd["groups"] if g["group_id"] == ind["group_id"])
                susp |= grp["conditions_met"] >= 2
            p = 0.0
            if s.gnn:
                p = float(pred["clients"][cid][s.gnn]["p_malicious"])
                if p >= self.p_thr:
                    reasons.append("gnn_p_at_or_above_p_thr")
                susp |= p >= self.p_susp
            excluded = bool(reasons)
            n_eff = min(n[cid], self.cap * med_n) if s.cap_n else float(n[cid])
            a[cid] = 0.0 if excluded else float(n_eff * trust * (1.0 - p))
            rows.append({
                "client_id": cid, "n_k": int(n[cid]), "n_effective": float(n_eff), "trust_signal": s.signal,
                "trust": trust, "T": rec.get("T") if rec else None, "T_cur": rec.get("T_cur") if rec else None,
                "T_mem": rec.get("T_mem") if rec else None, "z": rec.get("z") if rec else None,
                "trust_variance": (m5.get(cid) or rec or {}).get("trust_variance") if s.trust else None,
                "stability": (m5.get(cid) or rec or {}).get("stability") if s.trust else None,
                "reliability": rec.get("reliability") if rec else None,
                "coordination": ({k: ind[k] for k in ("coord_1", "coord_2", "coord_3", "coord_4", "gate",
                                                      "coordinated", "group_id")} if ind else None),
                "p_malicious": p if s.gnn else None, "gnn_variant": {"M7": "G7", "M8": "G8"}.get(s.gnn),
                "excluded": excluded, "exclusion_reasons": reasons,
                "status": "fdia_attacker" if excluded else ("suspicious" if susp else "genuine"),
                "a_k": a[cid]})
        total = sum(a.values())
        fallback = total <= self.eps
        norm = {cid: (0.0 if fallback else a[cid] / total) for cid in ids}
        for row in rows:
            row["weight"] = norm[row["client_id"]]
        dec = Decision(r, s.name, ids, a, norm, fallback, rows,
                       crd["groups"] if crd else [], crd["similarity_threshold"] if crd else None)
        self.log.append(dec)
        return dec

    # ------------------------------------------------------------------ the finalized architecture
    def _proposed(self, st) -> Decision:
        """Trust-aware aggregation: S_k = T_k * (1 - P_k), alpha_k = S_k / sum_j S_j.

        Both inputs are the current round's: T_k is read from the round's trust record (Step 1 voltage
        trust) and P_k from the round's GNN prediction (Step 4), each checked to belong to round r before
        the weights are formed. The client's sample count takes no part, nothing is capped, and no client
        is excluded: a client the detector distrusts is attenuated by its own S_k and nothing else.
        """
        s, r = self.spec, st.round
        trec = self._round_records(r, s.trust) if s.trust else {}
        ids, _ = server_view(st)
        n = {u.client_id: u.n_samples for u in st.updates}        # logged for audit only, never a weight
        pred = self.g.predictions[-1]
        if pred["round"] != r:
            raise RuntimeError(f"GNN has not scored round {r} before the decision")
        crd = None
        if s.needs_coordination_observer:
            crd = self.c.coordination_rounds[-1]
            if crd["round"] != r:
                raise RuntimeError(f"coordination has not scored round {r} before the decision")

        rows, S = [], {}
        for cid in ids:
            rec = trec.get(cid) or {}
            trust = rec.get("T", rec.get("T_cur"))
            if trust is None:
                raise RuntimeError(f"no current-round trust for {cid}")
            t_k = float(trust)
            p_k = float(pred["clients"][cid][s.gnn]["p_malicious"])
            S[cid] = t_k * (1.0 - p_k)
            ind = crd["client_indicators"][cid] if crd else None
            rows.append({
                "client_id": cid, "n_k": int(n[cid]), "n_effective": None, "trust_signal": "T",
                "trust": t_k, "T": t_k, "T_cur": rec.get("T_cur"), "T_mem": rec.get("T_mem"),
                "z": rec.get("z"), "trust_variance": rec.get("trust_variance"),
                "stability": rec.get("stability"), "reliability": rec.get("reliability"),
                "coordination": ({k: ind[k] for k in ("coord_1", "coord_2", "coord_3", "coord_4", "gate",
                                                      "coordinated", "group_id")} if ind else None),
                "p_malicious": p_k, "gnn_variant": "client-level (3 features)",
                "S_k": S[cid], "a_k": S[cid],
                # No client is removed from aggregation. `status` reports where the probability sits
                # against the GNN's own calibrated thresholds from Step 4; it is a label on the output,
                # not a gate on the weight, and no new threshold is introduced here.
                "excluded": False, "exclusion_reasons": [],
                "status": ("fdia_attacker" if p_k >= self.p_thr
                           else ("suspicious" if p_k >= self.p_susp else "genuine"))})

        total = sum(S.values())
        degenerate = total <= self.eps
        if degenerate:
            # Every score is numerically zero. Participation is preserved with equal weights rather than
            # returning NaN, dropping the round or inventing a different trust formula.
            weights = {cid: 1.0 for cid in ids}
            total = float(len(ids))
        else:
            weights = dict(S)
        norm = {cid: (weights[cid] / total if total > 0 else 0.0) for cid in ids}
        for row in rows:
            row["alpha_k"] = norm[row["client_id"]]
            row["weight"] = norm[row["client_id"]]
            row["uniform_fallback"] = degenerate
        dec = Decision(r, s.name, ids, weights, norm, False, rows,
                       crd["groups"] if crd else [], crd["similarity_threshold"] if crd else None)
        self.log.append(dec)
        return dec

    def _trust_only(self, st) -> Decision:
        """FedAvg + Trust: alpha_k = T_k / sum_j T_j, with T_k the current round's voltage trust.

        The intermediate method. No GNN probability, no graph, no coordination, no exclusion, no cap and
        no sample count take part, so the only difference from standard FedAvg is the trust weighting.
        """
        s, r = self.spec, st.round
        trec = self._round_records(r, s.trust) if s.trust else {}
        ids, _ = server_view(st)
        n = {u.client_id: u.n_samples for u in st.updates}        # logged for audit only, never a weight
        rows, T = [], {}
        for cid in ids:
            rec = trec.get(cid) or {}
            value = rec.get("T", rec.get("T_cur"))
            if value is None:
                raise RuntimeError(f"no current-round trust for {cid}")
            T[cid] = float(value)
            rows.append({"client_id": cid, "n_k": int(n[cid]), "n_effective": None, "trust_signal": "T",
                         "trust": T[cid], "T": T[cid], "T_cur": rec.get("T_cur"), "T_mem": rec.get("T_mem"),
                         "z": rec.get("z"), "trust_variance": rec.get("trust_variance"),
                         "stability": rec.get("stability"), "reliability": rec.get("reliability"),
                         "coordination": None, "p_malicious": None, "gnn_variant": None,
                         "S_k": T[cid], "a_k": T[cid],
                         "excluded": False, "exclusion_reasons": [], "status": "genuine"})
        total = sum(T.values())
        degenerate = total <= self.eps
        weights = {cid: 1.0 for cid in ids} if degenerate else dict(T)
        total = float(len(ids)) if degenerate else total
        norm = {cid: (weights[cid] / total if total > 0 else 0.0) for cid in ids}
        for row in rows:
            row["alpha_k"] = norm[row["client_id"]]
            row["weight"] = norm[row["client_id"]]
            row["uniform_fallback"] = degenerate
        dec = Decision(r, s.name, ids, weights, norm, False, rows, [], None)
        self.log.append(dec)
        return dec
