"""Feature standardiser fitted on TRAINING graphs only, saved with its provenance."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeatureScaler:
    mean: np.ndarray
    scale: np.ndarray
    provenance: dict

    @classmethod
    def fit(cls, X: np.ndarray, provenance: dict) -> "FeatureScaler":
        if provenance.get("split") != "train":
            raise ValueError("the GNN scaler may only be fitted on training graphs")
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        scale = np.where(std > 0, std, 1.0)                    # constant columns (e.g. M7 coord features) -> 1
        return cls(mean, scale, provenance)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.scale).astype(np.float32)

    def to_json(self) -> dict:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "provenance": self.provenance,
                "sha256": hashlib.sha256(json.dumps([self.mean.tolist(), self.scale.tolist()]).encode()).hexdigest()}

    @classmethod
    def from_json(cls, d: dict) -> "FeatureScaler":
        return cls(np.array(d["mean"]), np.array(d["scale"]), d["provenance"])
