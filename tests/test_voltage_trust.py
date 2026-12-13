"""The voltage-based client trust calculator: T_k = 1 / (1 + mean|V - 230|).

These tests pin the formula, its monotonicity and its inputs. The input tests matter as much as the
arithmetic: the value must come from the client's own local training records and from nothing else --
not a model update, not the global dataset, not the validation or test split.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

from fdia.attacks.client_data import ClientRoundData
from fdia.data.preprocess import NominalRanges
from fdia.trust import voltage as V

ROOT = Path(__file__).resolve().parents[1]


def ranges_with_voltage(lo: float = 210.0, hi: float = 250.0) -> NominalRanges:
    """Minimal ranges whose first column is the voltage feature, as the prepared data has it."""
    names = (V.VOLTAGE_FEATURE, "Current (A)")
    return NominalRanges(features=names, lo=np.array([lo, 0.0]), hi=np.array([hi, 100.0]),
                         provenance={"test": True})


def client_data(volts, ranges, cid="c00", r=1, y=None) -> ClientRoundData:
    """A client's round data holding the given volts, scaled exactly as the pipeline scales it."""
    raw = np.column_stack([np.asarray(volts, dtype=np.float64), np.full(len(volts), 50.0)])
    X = ((raw - ranges.lo) / ranges.width).astype(np.float32)
    labels = np.zeros(len(volts), np.int8) if y is None else np.asarray(y, np.int8)
    return ClientRoundData(cid, r, X, labels, len(volts))


# ---------------------------------------------------------------- the formula
def test_a_client_at_exactly_nominal_voltage_has_trust_one():
    assert V.voltage_deviation([230.0] * 7) == 0.0
    assert V.voltage_trust([230.0] * 7) == 1.0
    assert V.trust_from_deviation(0.0) == 1.0


def test_trust_matches_the_stated_formula():
    volts = [228.0, 232.0, 235.0, 230.0]              # deviations 2, 2, 5, 0 -> mean 2.25
    assert V.voltage_deviation(volts) == pytest.approx(2.25, abs=1e-12)
    assert V.voltage_trust(volts) == pytest.approx(1.0 / 3.25, abs=1e-12)


def test_a_smaller_deviation_gives_higher_trust():
    near = V.voltage_trust([229.0, 231.0])            # D = 1
    far = V.voltage_trust([200.0, 260.0])             # D = 30
    assert near > far
    assert 0.0 < far < near <= 1.0


def test_trust_decreases_monotonically_as_deviation_grows():
    ds = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0, 1e6]
    ts = [V.trust_from_deviation(d) for d in ds]
    assert all(a > b for a, b in zip(ts, ts[1:])), ts
    assert ts[0] == 1.0 and ts[-1] > 0.0              # always positive, never zero or negative
    # and the same holds through the readings-level entry point
    spread = [V.voltage_trust([230.0 - d, 230.0 + d]) for d in (0.0, 1.0, 4.0, 9.0, 40.0)]
    assert all(a > b for a, b in zip(spread, spread[1:]))


def test_deviation_is_symmetric_above_and_below_nominal():
    assert V.voltage_trust([200.0]) == V.voltage_trust([260.0])


def test_the_calculation_is_numerically_safe():
    assert V.trust_from_deviation(1e308) > 0.0        # no overflow, no division by zero
    with pytest.raises(ValueError):
        V.voltage_deviation([])                       # no records -> no trust, rather than a made-up value
    with pytest.raises(ValueError):
        V.voltage_deviation([230.0, float("nan")])
    with pytest.raises(ValueError):
        V.trust_from_deviation(-1.0)


def test_the_value_is_deterministic_for_the_same_local_data():
    volts = [221.5, 236.25, 230.0, 244.0, 208.75]
    first = V.voltage_trust(volts)
    assert all(V.voltage_trust(volts) == first for _ in range(5))
    assert V.voltage_trust(list(reversed(volts))) == pytest.approx(first, abs=1e-12)


# ---------------------------------------------------------------- the inputs
def test_voltages_are_recovered_from_the_client_matrix_in_volts():
    rg = ranges_with_voltage()
    volts = [212.0, 230.0, 248.0]
    got = V.raw_voltages(client_data(volts, rg), rg)
    assert got == pytest.approx(np.array(volts), abs=1e-3)


def test_an_injected_reading_outside_the_nominal_range_still_reaches_the_trust_value():
    """An attacker's falsified voltage must not be clipped away by the scaling round trip."""
    rg = ranges_with_voltage()
    got = V.raw_voltages(client_data([120.0, 330.0], rg), rg)
    assert got == pytest.approx(np.array([120.0, 330.0]), abs=1e-2)
    t, d = V.client_trust(client_data([120.0, 330.0], rg), rg)
    assert d == pytest.approx(105.0, abs=1e-2) and t < 0.01


def test_each_client_is_read_only_from_its_own_records():
    rg = ranges_with_voltage()
    quiet = client_data([230.0, 230.0], rg, cid="c00")
    noisy = client_data([180.0, 280.0], rg, cid="c01")
    t_quiet, _ = V.client_trust(quiet, rg)
    t_noisy, _ = V.client_trust(noisy, rg)
    assert t_quiet == 1.0 and t_noisy < t_quiet
    # the other client's records are not consulted: the values are unchanged when computed alone
    assert V.client_trust(quiet, rg)[0] == t_quiet
    assert V.client_trust(noisy, rg)[0] == t_noisy


def test_the_source_module_touches_no_update_global_validation_or_test_data():
    """The calculator's inputs are structural, so check the module itself, not just one call."""
    # Checked over the identifiers the module actually uses, not its text: the docstring names the
    # mechanisms this module replaces, and a substring scan would match that prose.
    import ast
    tree = ast.parse(inspect.getsource(V))
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            used.add(getattr(node, "module", "") or "")
            used.update(a.name for a in node.names)
    for forbidden in ("delta", "deltas", "update_norm_ratio", "median_reference", "robust_deviation",
                      "mad_scale", "server_view", "p_malicious", "proba", "X_test", "X_val"):
        assert forbidden not in used, forbidden
    for mod in used:
        assert "gnn" not in mod and "coordination" not in mod and "decision" not in mod, mod
    sig = inspect.signature(V.client_trust).parameters
    assert list(sig) == ["data", "ranges", "nominal", "n_measurements"]


def test_the_round_source_reads_each_client_through_the_bound_provider():
    rg = ranges_with_voltage()
    data = {"c00": [230.0, 230.0], "c01": [225.0, 235.0], "c02": [190.0, 190.0]}
    asked = []

    def provider(cid, r):
        asked.append((cid, r))
        return client_data(data[cid], rg, cid=cid, r=r)

    vt = V.VoltageTrust()
    assert not vt.bound
    with pytest.raises(RuntimeError):
        vt.for_round(1, ["c00"])
    vt.bind_client_data(provider, rg)
    got = vt.for_round(3, ["c00", "c01", "c02"])
    assert asked == [("c00", 3), ("c01", 3), ("c02", 3)]      # one read per client, that round only
    assert got["c00"][0] == 1.0
    assert got["c01"][1] == pytest.approx(5.0, abs=1e-3)
    assert got["c02"][0] < got["c01"][0] < got["c00"][0]


def test_the_round_source_rejects_data_for_the_wrong_client_or_round():
    rg = ranges_with_voltage()
    vt = V.VoltageTrust()
    vt.bind_client_data(lambda cid, r: client_data([230.0], rg, cid="other", r=r), rg)
    with pytest.raises(ValueError):
        vt.for_round(1, ["c00"])


# ---------------------------------------------------------------- the temporary adapter
def test_the_adapter_carries_the_voltage_value_and_marks_itself():
    rec = V.legacy_trust_record("c00", 0.25, 3.0)
    assert rec["trust_source"] == "voltage"
    assert rec["T"] == rec["T_cur"] == rec["T_mem"] == 0.25
    assert rec["deviation"] == rec["voltage_deviation"] == 3.0
    # placeholders, not measurements: no robust z, variance, stability or reliability exists here
    assert rec["z"] == 0.0 and rec["trust_variance"] == 0.0
    assert rec["stability"] == 1.0 and rec["reliability"] == 1.0
    assert rec["excluded"] is False and rec["exclusion_reason"] is None


def test_the_adapter_is_marked_temporary_in_the_source():
    src = (ROOT / "src/fdia/trust/voltage.py").read_text()
    assert "TEMPORARY COMPATIBILITY ADAPTER" in src


# ---------------------------------------------------------------- the pipeline still runs
def test_a_live_demonstration_run_uses_voltage_trust_end_to_end():
    """The round loop still executes, and the trust it records is the voltage value for that client.

    This is the integration check: the observer is bound to the client data provider by the runner, the
    decider and the GNN still run, and the trust reported for a client with an extreme reading is below
    that of a client sitting at nominal.
    """
    from fdia.config import load_config
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p4 import load_models
    from fdia.pipeline.p9_demo import DEMO_VOLTAGE_TRUST, VOLTAGE, demo_run

    assert DEMO_VOLTAGE_TRUST is True
    cfg = load_config(ROOT / "config/default.yaml")
    prepared = prepare(cfg, ROOT, write=False)
    models = load_models(ROOT / "results/p4/gnn")
    measurements = {"c00": {VOLTAGE: 230.0}, "c01": {VOLTAGE: 230.0}, "c02": {VOLTAGE: 230.0},
                    "c03": {VOLTAGE: 230.0}, "c04": {VOLTAGE: 150.0}}
    res = demo_run(ROOT, 5, 2, 901, measurements, prepared, models)

    assert res["rounds"] == 2 and len(res["rounds_detail"]) == 2
    trust = {c["client_id"]: c["trust"] for c in res["clients"]}
    assert set(trust) == set(measurements)
    assert all(0.0 < t <= 1.0 for t in trust.values())
    assert trust["c04"] < min(trust[c] for c in ("c00", "c01", "c02", "c03"))


def test_the_research_path_still_runs_on_the_earlier_trust_source():
    """The stored matrix and its baselines are untouched this step, so the default source is unchanged."""
    from fdia.config import load_config
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p5 import build_components
    cfg = load_config(ROOT / "config/default.yaml", overrides={"method.name": "M2"})
    prepared = prepare(cfg, ROOT, write=False)
    _, _, _, (tobs, _, _), info = build_components(cfg, ROOT, prepared, "t_research", None)
    assert tobs.source == "update" and info["trust_source"] == "update"
    _, _, _, (tobs_v, _, _), info_v = build_components(cfg, ROOT, prepared, "t_demo", None, voltage_trust=True)
    assert tobs_v.source == "voltage" and info_v["trust_source"] == "voltage"


# ---------------------------------------------------------------- which local rows are measurements
def test_the_synthetic_example_rows_are_not_averaged_into_the_deviation():
    """Every client, honest or not, holds a block of synthetic FDIA example records with deliberately
    extreme voltages. Averaging them in would add the same large constant to every client and bury the
    differences the trust value exists to express."""
    rg = ranges_with_voltage()
    d = client_data([230.0, 230.0, 900.0, 900.0], rg)      # two measurements, then two examples
    t, dev = V.client_trust(d, rg, n_measurements=2)
    assert dev == 0.0 and t == 1.0
    t_all, dev_all = V.client_trust(d, rg)                 # count unknown -> every row
    assert dev_all == pytest.approx(335.0) and t_all < 0.01


def test_an_attackers_falsified_records_still_reach_the_trust_value():
    """A falsified reading sits inside the measurement rows, so it is never selected away."""
    rg = ranges_with_voltage()
    honest = client_data([229.0, 231.0, 900.0], rg)
    poisoned = client_data([229.0, 400.0, 900.0], rg)      # second measurement falsified in place
    assert (V.client_trust(poisoned, rg, n_measurements=2)[0]
            < V.client_trust(honest, rg, n_measurements=2)[0])


def test_the_row_selection_reads_no_label_and_degrades_safely():
    rg = ranges_with_voltage()
    volts = np.array([230.0, 231.0, 900.0])
    assert V.measurement_voltages(volts, 2).tolist() == [230.0, 231.0]
    for bad in (None, 0, -1, 99):                          # unknown or nonsensical -> use everything
        assert V.measurement_voltages(volts, bad).tolist() == volts.tolist()
    src = (ROOT / "src/fdia/trust/voltage.py").read_text()
    assert "data.y" not in src and "attacks" not in src.split('"""')[2]
