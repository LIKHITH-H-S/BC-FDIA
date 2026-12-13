"""Frozen nominal min-max ranges and scaling.

Ranges live in a config file (scaling.ranges_file). They are derived once from the TRAINING
split (rounded outward to a readable step) and then frozen: later runs load the file and never
re-derive it unless explicitly asked. Every client scales with the same ranges; no
client-specific statistics exist. [REC]
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class NominalRanges:
    features: tuple[str, ...]
    lo: np.ndarray
    hi: np.ndarray
    provenance: dict

    @property
    def width(self) -> np.ndarray:
        return self.hi - self.lo

    def subset(self, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = np.array([self.features.index(n) for n in names])
        return idx, self.lo[idx], self.hi[idx]

    def digest(self) -> str:
        payload = repr((self.features, self.lo.tolist(), self.hi.tolist()))
        return hashlib.sha256(payload.encode()).hexdigest()


def _outward(lo: float, hi: float) -> tuple[float, float]:
    """Round [lo, hi] outward to one decimal step below the range's order of magnitude."""
    span = hi - lo
    if span <= 0:                      # constant column: give it a unit-width range
        return float(lo), float(lo + 1)
    step = 10 ** (math.floor(math.log10(span)) - 1)
    return round(math.floor(lo / step) * step, 10), round(math.ceil(hi / step) * step, 10)


def derive_ranges(train_features: pd.DataFrame, provenance: dict) -> NominalRanges:
    lo, hi = [], []
    for col in train_features.columns:
        a, b = _outward(float(train_features[col].min()), float(train_features[col].max()))
        lo.append(a)
        hi.append(b)
    return NominalRanges(tuple(train_features.columns), np.array(lo), np.array(hi), provenance)


def save_ranges(ranges: NominalRanges, path: Path) -> None:
    doc = {
        "frozen": True,
        "provenance": ranges.provenance,
        "ranges": {f: {"lo": float(l), "hi": float(h)} for f, l, h in zip(ranges.features, ranges.lo, ranges.hi)},
    }
    header = ("# Frozen nominal feature ranges [REC]. Derived once from the training split;\n"
              "# do not edit by hand. Regenerate only with `prepare --rederive-ranges`.\n")
    path.write_text(header + yaml.safe_dump(doc, sort_keys=False))


def load_ranges(path: Path, feature_columns: list[str]) -> NominalRanges:
    doc = yaml.safe_load(path.read_text())
    r = doc["ranges"]
    if list(r.keys()) != list(feature_columns):
        raise ValueError("nominal ranges file does not match the configured feature columns/order")
    lo = np.array([r[f]["lo"] for f in feature_columns], dtype=float)
    hi = np.array([r[f]["hi"] for f in feature_columns], dtype=float)
    if np.any(hi <= lo):
        raise ValueError("nominal ranges must have hi > lo for every feature")
    return NominalRanges(tuple(feature_columns), lo, hi, doc.get("provenance", {}))


def scale(X_raw: np.ndarray, ranges: NominalRanges) -> np.ndarray:
    """Min-max scale raw feature matrix (columns in ranges.features order). Injected values may
    fall outside [0, 1]; that is intended."""
    return ((X_raw - ranges.lo) / ranges.width).astype(np.float32)
