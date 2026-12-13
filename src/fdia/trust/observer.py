"""TrustObserver: plugs the trust engines into the FL round loop without touching aggregation.

It reads only the update vectors the server received (RoundState.updates[*].delta and client_id).
It never sees ground truth, attack plans, evaluation sets, labels or self-reported losses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import TrustCfg
from ..io.writer import write_json
from ..ordering import server_view
from .engine import TrustEngine
from .history import TrustHistory
from .thresholds import ThresholdSet
from .voltage import legacy_trust_record


class TrustObserver:
    """Produces each round's trust records.

    Two sources exist while the finalized architecture is being brought in:

      voltage (`VoltageTrust` passed in)  T_k = 1 / (1 + mean|V - 230|) over the client's own local
                                          training records. This is the architecture's trust.
      update  (no voltage source passed)  the earlier update-deviation engines M2-M5. Retained only so
                                          that the stored experiment matrix and its calibration can
                                          still be reproduced exactly; it is not the new trust.

    Either way the observer reads no ground truth, no attack plan, no labels and no evaluation data.
    """

    def __init__(self, run_id: str, cfg: TrustCfg, thresholds: ThresholdSet | None, voltage=None):
        self.run_id, self.cfg, self.th = run_id, cfg, thresholds
        self.voltage = voltage
        self.engines = {m: TrustEngine(m, cfg.mad_scale, cfg.epsilon, cfg.alpha, cfg.variance_window, cfg.r_min,
                                       thresholds.for_method(m) if thresholds else None)
                        for m in cfg.methods}
        self.histories = {m: TrustHistory(run_id, m) for m in cfg.methods}

    @property
    def source(self) -> str:
        return "voltage" if self.voltage is not None else "update"

    def bind_client_data(self, provider, ranges, measurement_counts=None) -> None:
        """Called by the runner once the clients exist; only the voltage source needs it."""
        if self.voltage is not None:
            self.voltage.bind_client_data(provider, ranges, measurement_counts)

    def on_round(self, r: int, client_ids: list[str], deltas: np.ndarray, reference=None) -> None:
        if self.voltage is not None:
            # TEMPORARY while the downstream modules still read the old record shape: one voltage trust
            # value per client, written into every configured method's history so the round loop, the
            # decider and the GNN feature builder keep running unchanged.
            trust = self.voltage.for_round(r, list(client_ids))
            for m in self.histories:
                self.histories[m].add(r, [legacy_trust_record(c, *trust[c]) for c in client_ids])
            return
        for m, eng in self.engines.items():
            self.histories[m].add(r, eng.observe(r, client_ids, deltas, reference))

    def on_round_state(self, st) -> None:
        ids, D = server_view(st)
        self.on_round(st.round, ids, D, getattr(st, "reference_delta", None))

    def write(self, out_dir: Path) -> dict[str, str]:
        files = {}
        for m, h in self.histories.items():
            files[m] = write_json(out_dir / f"trust/{m}.json", {
                "run_id": self.run_id, "method": m, "phase": "P2",
                "aggregation": "fedavg (trust decisions are logged only and do not change the global model)",
                "trust_source": self.source,
                "parameters": {"mad_scale": self.cfg.mad_scale, "epsilon": self.cfg.epsilon, "alpha": self.cfg.alpha,
                               "memory_init": self.cfg.memory_init, "variance_window": self.cfg.variance_window,
                               "r_min": self.cfg.r_min},
                "thresholds": self.th.for_method(m).__dict__ if self.th and m != "M2" else None,
                "calibration_file": self.th.source if self.th else None,
                "calibration_sha256": self.th.sha256 if self.th else None,
                "rounds": h.rounds})
        return files
