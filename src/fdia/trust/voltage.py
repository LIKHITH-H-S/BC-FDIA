"""Client-level trust from the client's own local voltage behaviour (finalized architecture, step 1).

    client local training records
            |
            v
    voltage column  (Voltage (V), recovered in volts)
            |
            v
    D_k = mean(|V_i - 230|)          mean absolute deviation from the nominal supply voltage
            |
            v
    T_k = 1 / (1 + D_k)              smaller deviation -> higher trust, always in (0, 1]

What this module deliberately does NOT use, because the finalized architecture replaces it:
no distance to the median update, no robust z, no MAD over updates, no trust memory, no trust
variance, no stability and no reliability term. Nothing here reads a model update, the global
dataset, the validation split, the test split or any GNN output. The only input is the set of
records the client itself trains on in that round, which for an attacking client is its injected
data -- that is the signal the architecture intends to pick up.

It is also not the demonstration's voltage-band classifier (`fdia.demo.measurement`). That module
sorts a single reading into trusted/suspicious/malicious bands for display; this one produces a
continuous trust value from a client's whole local record set. They are separate on purpose.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from ..data.preprocess import NominalRanges

#: The nominal supply voltage every client's readings are judged against.
NOMINAL_VOLTAGE = 230.0
#: Name of the voltage column as it appears in the prepared feature matrix.
VOLTAGE_FEATURE = "Voltage (V)"


def voltage_deviation(volts: Iterable[float], nominal: float = NOMINAL_VOLTAGE) -> float:
    """D_k: the mean absolute deviation of a client's voltage readings from the nominal voltage.

    Computed in float64. A client with no readings has no voltage behaviour to judge, so this raises
    rather than inventing a deviation; a non-finite reading is a data defect and raises too, because
    silently dropping it would quietly change which records the trust value speaks for.
    """
    v = np.asarray(list(volts), dtype=np.float64)
    if v.size == 0:
        raise ValueError("voltage deviation is undefined for a client with no local records")
    if not np.isfinite(v).all():
        raise ValueError("non-finite voltage reading in the client's local records")
    return float(np.mean(np.abs(v - float(nominal))))


def trust_from_deviation(deviation: float) -> float:
    """T_k = 1 / (1 + D_k).

    D_k >= 0 by construction, so the denominator is at least 1: the division cannot overflow, divide
    by zero, or return a negative or zero trust. D_k = 0 gives exactly 1.0.
    """
    d = float(deviation)
    if not np.isfinite(d):
        raise ValueError("voltage deviation must be finite")
    if d < 0.0:
        raise ValueError("voltage deviation cannot be negative")
    return 1.0 / (1.0 + d)


def voltage_trust(volts: Iterable[float], nominal: float = NOMINAL_VOLTAGE) -> float:
    """T_k straight from a client's voltage readings."""
    return trust_from_deviation(voltage_deviation(volts, nominal))


def raw_voltages(data, ranges: NominalRanges) -> np.ndarray:
    """Recover the client's voltage readings in volts from its scaled training matrix.

    The pipeline hands the trainer min-max scaled features; scaling is affine per column, so the
    original volts come back exactly as V = x * (hi - lo) + lo, up to the float32 the scaled matrix is
    stored in (on the 210-250 V nominal range that is a rounding error far below a meaningful
    difference in a reading). Injected values fall outside the nominal range and are preserved by the
    same inverse, which is the point: an attacker's falsified voltage must reach the trust calculation.
    """
    idx, lo, hi = ranges.subset([VOLTAGE_FEATURE])
    col = int(idx[0])
    if data.X.ndim != 2 or data.X.shape[1] <= col:
        raise ValueError("client matrix does not contain the voltage column")
    return data.X[:, col].astype(np.float64) * float(hi[0] - lo[0]) + float(lo[0])


def measurement_voltages(volts: np.ndarray, n_measurements: int | None) -> np.ndarray:
    """The client's own supply readings, taken from the front of its local matrix.

    A client's round matrix is its own measurement records followed by a block of synthetic FDIA
    example records that the pipeline gives to EVERY client, honest or attacking, so that the local
    model has positive examples to learn from. Those examples are constructed rather than measured and
    carry deliberately extreme voltages: on the prepared data they sit 251.65 V from nominal on average,
    against 9.91 V for the real records. Averaging them in adds nearly the same large constant to every
    client and buries the differences the trust value exists to express -- measured on one attacked run,
    it shrank the honest-to-attacker separation from 50x to 9x.

    The split is positional: the measurement rows come first, and `n_measurements` is their count, taken
    from the client's own partition. No label, no provenance and no attack information is read to make
    this selection, so a falsified reading inside those rows is kept, which is the intended behaviour --
    an attacker's injected voltages must reach its trust value.

    `None` means the caller does not know the split and every row is used.
    """
    if n_measurements is None:
        return volts
    n = int(n_measurements)
    if n <= 0 or n > len(volts):
        return volts
    return volts[:n]


def client_trust(data, ranges: NominalRanges, nominal: float = NOMINAL_VOLTAGE,
                 n_measurements: int | None = None) -> tuple[float, float]:
    """(T_k, D_k) for one client in one round, from that client's own local training records."""
    volts = measurement_voltages(raw_voltages(data, ranges), n_measurements)
    d = voltage_deviation(volts, nominal)
    return trust_from_deviation(d), d


@dataclass
class VoltageTrust:
    """Per-round client trust, read from each client's own local training data.

    Constructed unbound: `ExperimentRunner` binds the data provider and the scaling ranges once it has
    built its clients, so nothing upstream needs to know about the round loop.
    """
    nominal: float = NOMINAL_VOLTAGE
    measurement_counts: dict | None = None     # client_id -> number of its own measurement rows
    provider: Callable[[str, int], object] | None = None
    ranges: NominalRanges | None = None

    @property
    def bound(self) -> bool:
        return self.provider is not None and self.ranges is not None

    def bind_client_data(self, provider, ranges: NominalRanges,
                         measurement_counts: dict | None = None) -> None:
        self.provider, self.ranges = provider, ranges
        self.measurement_counts = measurement_counts

    def for_round(self, r: int, client_ids: list[str]) -> dict[str, tuple[float, float]]:
        """{client_id: (T_k, D_k)} for this round. Each client is read separately; no client's records,
        and no global, validation or test data, enter another client's value."""
        if not self.bound:
            raise RuntimeError("VoltageTrust was never bound to the client data provider")
        out = {}
        for cid in client_ids:
            data = self.provider(cid, r)
            if data.client_id != cid or data.round != r:
                raise ValueError(f"data provider returned {data.client_id}/{data.round}, expected {cid}/{r}")
            n = (self.measurement_counts or {}).get(cid)
            out[cid] = client_trust(data, self.ranges, self.nominal, n)
        return out


# --------------------------------------------------------------------------------------------------
# TEMPORARY COMPATIBILITY ADAPTER -- remove when the GNN features, the graph and the aggregation are
# rebuilt in the following steps.
#
# Downstream code (the decider, the GNN feature builder, the stored trust history) still expects the
# record shape the old update-deviation engine produced. Until those modules are rebuilt, this fills
# that shape from T_k. Only `T`, `T_cur`, `T_mem` and `deviation` carry meaning here, and they all
# carry the same voltage-derived value. The remaining fields are placeholders that exist so the round
# loop keeps running; they are NOT measurements and must not be read as results:
#
#   z                0.0   -- no robust z exists under voltage trust
#   trust_variance   0.0   -- no variance term in the finalized architecture
#   stability        1.0   -- no stability term
#   reliability      1.0   -- no reliability term (the GNN feature builder rejects None)
#   excluded         False -- trust no longer excludes; it weights, via T_k
# --------------------------------------------------------------------------------------------------
ADAPTER_PLACEHOLDERS = {"z": 0.0, "trust_variance": 0.0, "stability": 1.0, "reliability": 1.0}


def legacy_trust_record(client_id: str, trust: float, deviation: float, alpha: float | None = None) -> dict:
    """TEMPORARY: one voltage-trust value in the shape the old engine's consumers still read."""
    return {
        "client_id": client_id,
        "trust_source": "voltage",              # so a stored record is never mistaken for the old engine's
        "voltage_deviation": float(deviation),
        "deviation": float(deviation),
        "T": float(trust), "T_cur": float(trust), "T_mem": float(trust),
        "previous_T_mem": None, "alpha": alpha,
        "z": ADAPTER_PLACEHOLDERS["z"],
        "trust_variance": ADAPTER_PLACEHOLDERS["trust_variance"],
        "stability": ADAPTER_PLACEHOLDERS["stability"],
        "reliability": ADAPTER_PLACEHOLDERS["reliability"],
        "variance_threshold": None, "variance_excluded": False,
        "eligible_rounds": None, "non_excluded_rounds": None,
        "excluded": False, "exclusion_reason": None, "suspicious": False,
    }
