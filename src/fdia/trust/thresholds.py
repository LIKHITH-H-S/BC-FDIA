"""Threshold sets produced by honest-only calibration, and their loading/validation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from .engine import Thresholds


@dataclass(frozen=True)
class ThresholdSet:
    per_method: dict[str, Thresholds]
    source: str
    sha256: str

    def for_method(self, m: str) -> Thresholds:
        if m == "M2":
            return Thresholds()
        if m not in self.per_method:
            raise KeyError(f"calibration file has no thresholds for {m}")
        return self.per_method[m]


def trust_signature(cfg: Config) -> dict:
    t = cfg.trust
    return {"num_clients": cfg.fl.num_clients, "partition": cfg.partition.mode,
            "dirichlet_beta": cfg.partition.dirichlet_beta if cfg.partition.mode == "non_iid" else None,
            "mad_scale": t.mad_scale, "epsilon": t.epsilon, "alpha": t.alpha, "variance_window": t.variance_window,
            "r_min": t.r_min, **({"reference": "server", "server_records": t.server_records}
                                 if t.reference == "server" else {})}


def load_thresholds(path: Path, cfg: Config) -> ThresholdSet:
    raw = path.read_bytes()
    doc = json.loads(raw)
    if doc.get("kind") != "honest_only_calibration":
        raise ValueError(f"{path} is not an honest-only calibration file")
    if doc["signature"] != trust_signature(cfg):
        raise ValueError(f"calibration {path} was made for {doc['signature']}, run needs {trust_signature(cfg)}")
    per = {m: Thresholds(**{k: v["selected"].get(k) for k in ("T_min", "T_susp", "tau_var", "tau_var_susp")})
           for m, v in doc["methods"].items()}
    return ThresholdSet(per, str(path), hashlib.sha256(raw).hexdigest())
