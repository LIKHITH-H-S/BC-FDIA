"""CoordinationObserver: runs after the TrustObserver in the round loop and reads its M5 output.

Direction is one-way: trust -> coordination. This observer only reads `trust_observer.histories["M5"]`; it never
writes to the trust observer, and it cannot change the global model (FedAvg is untouched in P3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import CoordinationCfg
from ..io.writer import write_json
from ..ordering import server_view
from .detector import CoordinationDetector


class CoordinationObserver:
    is_coordination = True
    histories: dict = {}            # contributes no trust histories

    def __init__(self, run_id: str, cfg: CoordinationCfg, k: int, seed: int, theta_rho: float, pi: float,
                 trust_observer, thresholds_source: str | None = None, thresholds_sha256: str | None = None,
                 fixed_similarity_threshold: float | None = None, rolling=None):
        if "M5" not in trust_observer.histories:
            raise ValueError("coordination (M6) requires the M5 trust method")
        self.run_id, self.cfg, self.trust = run_id, cfg, trust_observer
        # `rolling` is the finalized architecture's similarity history. Supplied, every round's graph
        # comes from `build_dynamic_graph`, and the similarity observer must run before this one so the
        # current round is already in the history.
        self.detector = CoordinationDetector(cfg, k, seed, theta_rho, pi,
                                             fixed_similarity_threshold=fixed_similarity_threshold,
                                             rolling=rolling)
        self.rolling = rolling
        self.coordination_rounds: list[dict] = []
        self.graphs: list[dict] = []
        self.source, self.sha = thresholds_source, thresholds_sha256

    def on_round(self, r: int, client_ids: list[str], deltas: np.ndarray, reference=None) -> None:
        m5 = self.trust.histories["M5"].rounds[-1]
        if m5["round"] != r:
            raise RuntimeError("trust observer must run before the coordination observer in each round")
        if self.rolling is not None and self.rolling.latest_round != r:
            raise RuntimeError("the similarity observer must run before the coordination observer, so that "
                               f"round {r} is in the rolling history (latest: {self.rolling.latest_round})")
        rec, graph = self.detector.observe(r, client_ids, deltas, m5["clients"], reference)
        self.coordination_rounds.append({"run_id": self.run_id, **rec})
        self.graphs.append(graph)

    def on_round_state(self, st) -> None:
        ids, D = server_view(st)
        self.on_round(st.round, ids, D, getattr(st, "reference_delta", None))

    def write(self, out_dir: Path) -> dict[str, str]:
        files = {"M6": write_json(out_dir / "coordination/M6.json", {
            "run_id": self.run_id, "method": "M6", "phase": "P3",
            "definition": "M6 = M5 trust + coordinated-attack detection; decisions logged only, aggregation is FedAvg",
            "parameters": {"kappa": self.detector.kappa, "threshold_rule": "median + kappa * MAD (raw MAD, pairs i<j)",
                           "group_size_min": self.detector.m, "density_threshold": self.detector.theta_rho,
                           "persistence_window": self.detector.W, "persistence_pi": self.detector.pi,
                           "sync_quantile": self.cfg.sync_quantile, "sync_subsets": self.cfg.sync_subsets,
                           "coordination_seed": self.detector.seed, "gate_z": self.cfg.gate_z,
                           "max_group_share": self.cfg.max_group_share},
            "thresholds_source": self.source, "thresholds_sha256": self.sha,
            "rounds": self.coordination_rounds})}
        for gph in self.graphs:
            files[f"graph_{gph['round']:03d}"] = write_json(out_dir / f"coordination/graphs/round_{gph['round']:03d}.json",
                                                             {"run_id": self.run_id, **gph})
        return files
