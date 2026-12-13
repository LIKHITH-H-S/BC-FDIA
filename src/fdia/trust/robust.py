"""Reference, distance and robust normalisation (approved specification, Area 4).

Reference vector : element-wise median of the K received updates, median(Δ_1, ..., Δ_K).
                   Because every client starts from the same global model, ||w_k - w_med|| equals
                   ||Δ_k - median(Δ)|| exactly (the element-wise median commutes with a common shift).
Distance         : Euclidean norm d_k = ||Δ_k - median(Δ)||_2.
Median           : med = median_j d_j over the K clients of the round (numpy median; mean of the two middle
                   values for even K).
MAD              : MAD = median_j |d_j - med|.
z-score          : z_k = (d_k - med) / (mad_scale * MAD + epsilon), mad_scale = 1.4826, epsilon = 1e-8.
Zero-MAD         : no special case. With MAD = 0 the denominator is epsilon, so a client exactly at the median
                   distance gets z = 0 and any client above it gets a very large z (it departs from an exact
                   consensus). If all distances are equal every z is 0. This is the approved formula, unmodified.

No mean/standard-deviation normalisation is used anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobustDeviation:
    deviation: np.ndarray      # d_k
    z: np.ndarray              # robust z
    median: float              # med of d
    mad: float                 # MAD of d
    scale: float               # mad_scale * MAD + epsilon (the denominator actually used)
    zero_mad: bool


def median_reference(deltas: np.ndarray) -> np.ndarray:
    """Element-wise median over clients; deltas has shape (K, P)."""
    if deltas.ndim != 2 or deltas.shape[0] < 1:
        raise ValueError("deltas must have shape (K, P) with K >= 1")
    return np.median(deltas, axis=0)


def distances_to(deltas: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.linalg.norm(deltas - reference[None, :], axis=1)


def robust_z(d: np.ndarray, mad_scale: float, epsilon: float) -> RobustDeviation:
    d = np.asarray(d, dtype=np.float64)
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med)))
    scale = mad_scale * mad + epsilon
    return RobustDeviation(d, (d - med) / scale, med, mad, scale, mad == 0.0)


def robust_deviation(deltas: np.ndarray, mad_scale: float, epsilon: float, reference: np.ndarray | None = None
                     ) -> RobustDeviation:
    """reference=None -> element-wise median of the updates (main); else the server reference update (majority mode)."""
    ref = median_reference(deltas) if reference is None else np.asarray(reference, dtype=np.float64)
    return robust_z(distances_to(deltas, ref), mad_scale, epsilon)
