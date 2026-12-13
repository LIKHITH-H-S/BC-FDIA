"""FDIA primitives on raw-unit feature values (formulas from the approved specification).

Each primitive is split into a draw step (random parameters, which go into ground truth) and a
pure apply step, so any injected record can be reproduced exactly from its recorded parameters.
`cols` are column positions of the attacked features; `lo`, `hi`, `width` are their nominal ranges.
"""
from __future__ import annotations

import numpy as np

from ..config import AdditiveAttackCfg, ScalingAttackCfg, StealthyAttackCfg

# ---- scaling:  x' = s * x,  s ~ U(s_lo, s_hi)                          [DOC: D2]

def draw_scaling(g: np.random.Generator, cfg: ScalingAttackCfg) -> dict:
    return {"s": float(g.uniform(cfg.s_lo, cfg.s_hi))}


def apply_scaling(X: np.ndarray, cols: np.ndarray, s: float) -> np.ndarray:
    out = X.copy()
    out[:, cols] = out[:, cols] * s
    return out


# ---- additive: x' = x + eps, eps ~ N(mu*r, sigma*r) (relative) or N(raw_mu, raw_sigma) (raw)   [REC / DOC: D2]

def draw_additive(g: np.random.Generator, n: int, width: np.ndarray, cfg: AdditiveAttackCfg) -> dict:
    if cfg.mode == "relative":
        eps = g.normal(cfg.mu * width, cfg.sigma * width, size=(n, width.size))
        meta = {"mode": "relative", "mu": cfg.mu, "sigma": cfg.sigma}
    else:
        eps = g.normal(cfg.raw_mu, cfg.raw_sigma, size=(n, width.size))
        meta = {"mode": "raw", "mu": cfg.raw_mu, "sigma": cfg.raw_sigma}
    return {**meta, "epsilon": eps}


def apply_additive(X: np.ndarray, cols: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    out = X.copy()
    out[:, cols] = out[:, cols] + epsilon
    return out


# ---- stealthy within-range: x' = clip(x + delta, lo, hi), delta ~ U(-eta*r, eta*r)   [GUIDE concept, REC formula]

def draw_stealthy(g: np.random.Generator, shape: tuple[int, ...], width: np.ndarray,
                  cfg: StealthyAttackCfg) -> dict:
    delta = g.uniform(-cfg.eta * width, cfg.eta * width, size=shape + (width.size,))
    if cfg.direction == "up":
        delta = np.abs(delta)
    elif cfg.direction == "down":
        delta = -np.abs(delta)
    return {"eta": cfg.eta, "direction": cfg.direction, "delta": delta}


def apply_stealthy(X: np.ndarray, cols: np.ndarray, delta: np.ndarray, lo: np.ndarray,
                   hi: np.ndarray) -> np.ndarray:
    out = X.copy()
    out[:, cols] = np.clip(out[:, cols] + delta, lo, hi)
    return out


# ---- jitter for coordinated members: x'' = x' + N(0, jitter * r)          [REC]

def apply_jitter(X: np.ndarray, cols: np.ndarray, g: np.random.Generator, jitter: float,
                 width: np.ndarray) -> np.ndarray:
    if jitter <= 0:
        return X.copy()
    out = X.copy()
    out[:, cols] = out[:, cols] + g.normal(0.0, jitter * width, size=(X.shape[0], width.size))
    return out
