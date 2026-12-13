"""Apply primitives to blocks of records, returning the exact parameters used."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import AttackCfg
from ..data.preprocess import NominalRanges
from . import primitives as P


@dataclass(frozen=True)
class AttackSpace:
    """Attacked features: positions in the full feature vector and their nominal ranges."""
    names: tuple[str, ...]
    cols: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    @property
    def width(self) -> np.ndarray:
        return self.hi - self.lo

    @classmethod
    def build(cls, ranges: NominalRanges, attack_features: list[str]) -> "AttackSpace":
        cols, lo, hi = ranges.subset(attack_features)
        return cls(tuple(attack_features), cols, lo, hi)


def inject_per_record(X: np.ndarray, primitive: str, space: AttackSpace, g: np.random.Generator,
                      acfg: AttackCfg) -> tuple[np.ndarray, list[dict]]:
    """Inject every row of X with independently drawn parameters (labelled examples, eval sets)."""
    n = X.shape[0]
    if primitive == "scaling":
        out = X.copy()
        params = []
        for i in range(n):
            p = P.draw_scaling(g, acfg.scaling)
            out[i:i + 1] = P.apply_scaling(X[i:i + 1], space.cols, p["s"])
            params.append(p)
        return out, params
    if primitive == "additive":
        p = P.draw_additive(g, n, space.width, acfg.additive)
        out = P.apply_additive(X, space.cols, p["epsilon"])
        meta = {k: v for k, v in p.items() if k != "epsilon"}
        return out, [{**meta, "epsilon": p["epsilon"][i].tolist()} for i in range(n)]
    if primitive == "stealthy":
        p = P.draw_stealthy(g, (n,), space.width, acfg.stealthy)
        out = P.apply_stealthy(X, space.cols, p["delta"], space.lo, space.hi)
        meta = {"eta": p["eta"], "direction": p["direction"]}
        return out, [{**meta, "delta": p["delta"][i].tolist()} for i in range(n)]
    raise ValueError(f"unknown primitive {primitive}")


def reapply(x: np.ndarray, primitive: str, params: dict, space: AttackSpace) -> np.ndarray:
    """Reproduce one injected record from its recorded parameters (used by tests/auditing)."""
    X = x.reshape(1, -1)
    if primitive == "scaling":
        return P.apply_scaling(X, space.cols, params["s"])[0]
    if primitive == "additive":
        return P.apply_additive(X, space.cols, np.asarray(params["epsilon"]).reshape(1, -1))[0]
    if primitive == "stealthy":
        return P.apply_stealthy(X, space.cols, np.asarray(params["delta"]).reshape(1, -1), space.lo, space.hi)[0]
    raise ValueError(primitive)
