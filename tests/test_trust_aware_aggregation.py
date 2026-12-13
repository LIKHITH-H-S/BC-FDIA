"""Trust-aware aggregation on the live Proposed path: S_k = T_k (1 - P_k), alpha_k = S_k / sum_j S_j.

Pins the formula, the removal of data-size weighting, the cap and hard exclusion, the degenerate-case
fallback, and that the other methods' aggregation is untouched.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fdia.decision.decider import Decider
from fdia.decision.methods import METHODS

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- a decider driven by plain stubs
def make_decider(trust: dict, probs: dict, n_samples: dict | None = None, p_thr: float = 0.6,
                 p_susp: float = 0.3, round_no: int = 1) -> tuple[Decider, SimpleNamespace]:
    """A Proposed-path decider over fabricated round records, so the arithmetic is checkable by hand."""
    ids = list(trust)
    n = n_samples or {c: 100 for c in ids}

    trust_obs = SimpleNamespace(histories={"M5": SimpleNamespace(rounds=[{
        "round": round_no,
        "clients": [{"client_id": c, "T": trust[c], "T_cur": trust[c], "T_mem": trust[c], "z": 0.0,
                     "trust_variance": 0.0, "stability": 1.0, "reliability": 1.0,
                     "excluded": False, "exclusion_reason": None, "suspicious": False} for c in ids]}])})
    gnn_obs = SimpleNamespace(predictions=[{
        "round": round_no,
        "clients": {c: {"M8": {"p_malicious": probs[c]}} for c in ids}}])
    coord_obs = SimpleNamespace(coordination_rounds=[{
        "round": round_no, "groups": [], "similarity_threshold": 0.30,
        "client_indicators": {c: {"coord_1": False, "coord_2": False, "coord_3": False, "coord_4": False,
                                  "gate": False, "coordinated": False, "group_id": None} for c in ids}}])

    updates = [SimpleNamespace(client_id=c, n_samples=n[c],
                               delta=np.full(4, float(i + 1))) for i, c in enumerate(ids)]
    st = SimpleNamespace(round=round_no, updates=updates,
                         canonical=(ids, np.stack([u.delta for u in updates])))
    dec = Decider(METHODS["M8"], trust_obs, coord_obs, gnn_obs, p_thr, p_susp, proposed=True)
    return dec, st


def run(trust, probs, **kw):
    dec, st = make_decider(trust, probs, **kw)
    out = dec(st)
    return out, {r["client_id"]: r for r in out.clients}


# ---------------------------------------------------------------- the formula
def test_normal_multi_client_aggregation_follows_the_formula():
    trust = {"c00": 0.9, "c01": 0.6, "c02": 0.3}
    probs = {"c00": 0.1, "c01": 0.5, "c02": 0.9}
    out, rows = run(trust, probs)
    expected_s = {"c00": 0.9 * 0.9, "c01": 0.6 * 0.5, "c02": 0.3 * 0.1}
    total = sum(expected_s.values())
    for c, s in expected_s.items():
        assert rows[c]["S_k"] == pytest.approx(s)
        assert rows[c]["alpha_k"] == pytest.approx(s / total)
        assert out.normalised[c] == pytest.approx(s / total)


def test_the_alpha_weights_sum_to_one():
    for trust, probs in [({"a": 0.5, "b": 0.5}, {"a": 0.0, "b": 0.0}),
                         ({"a": 0.9, "b": 0.1, "c": 0.4}, {"a": 0.2, "b": 0.8, "c": 0.5}),
                         ({f"c{i:02d}": 0.1 * (i + 1) for i in range(9)},
                          {f"c{i:02d}": i / 10 for i in range(9)})]:
        out, _ = run(trust, probs)
        assert sum(out.normalised.values()) == pytest.approx(1.0, abs=1e-12)


def test_higher_trust_and_lower_probability_contribute_more():
    out, rows = run({"good": 0.9, "bad": 0.9}, {"good": 0.1, "bad": 0.8})
    assert rows["good"]["alpha_k"] > rows["bad"]["alpha_k"]
    out, rows = run({"good": 0.9, "bad": 0.2}, {"good": 0.3, "bad": 0.3})
    assert rows["good"]["alpha_k"] > rows["bad"]["alpha_k"]
    # and the ordering is strictly monotone in both inputs
    out, rows = run({"a": 0.8, "b": 0.6, "c": 0.4}, {"a": 0.1, "b": 0.1, "c": 0.1})
    assert rows["a"]["alpha_k"] > rows["b"]["alpha_k"] > rows["c"]["alpha_k"]
    out, rows = run({"a": 0.5, "b": 0.5, "c": 0.5}, {"a": 0.1, "b": 0.5, "c": 0.9})
    assert rows["a"]["alpha_k"] > rows["b"]["alpha_k"] > rows["c"]["alpha_k"]


# ---------------------------------------------------------------- what was removed
def test_the_sample_count_does_not_affect_the_weight():
    trust, probs = {"a": 0.5, "b": 0.5}, {"a": 0.2, "b": 0.2}
    even, rows_even = run(trust, probs, n_samples={"a": 100, "b": 100})
    skew, rows_skew = run(trust, probs, n_samples={"a": 10, "b": 10_000})
    assert rows_even["a"]["alpha_k"] == pytest.approx(rows_skew["a"]["alpha_k"])
    assert rows_skew["a"]["alpha_k"] == pytest.approx(0.5)
    assert rows_skew["b"]["alpha_k"] == pytest.approx(0.5)
    # n_k is still recorded for the audit trail, but is not part of the weight, and nothing is capped
    assert rows_skew["b"]["n_k"] == 10_000 and rows_skew["b"]["n_effective"] is None


def test_no_client_is_hard_excluded():
    out, rows = run({"a": 0.9, "hostile": 0.001}, {"a": 0.0, "hostile": 0.999})
    assert all(r["excluded"] is False and r["exclusion_reasons"] == [] for r in rows.values())
    assert rows["hostile"]["alpha_k"] > 0.0                      # attenuated, not removed
    assert rows["hostile"]["alpha_k"] < 1e-3
    assert out.fallback is False


def test_the_weight_is_not_capped():
    """One dominant client keeps its full share; nothing clips it."""
    out, rows = run({"big": 1.0, "small": 1e-6}, {"big": 0.0, "small": 0.0})
    assert rows["big"]["alpha_k"] == pytest.approx(1.0 / (1.0 + 1e-6))
    assert rows["big"]["alpha_k"] > 0.999


def test_the_old_trust_thresholds_take_no_part():
    """A trust record marked excluded by the old rules still receives its soft weight."""
    dec, st = make_decider({"a": 0.5, "b": 0.5}, {"a": 0.1, "b": 0.1})
    for rec in dec.t.histories["M5"].rounds[-1]["clients"]:
        rec.update(excluded=True, exclusion_reason="T_mem_below_T_min", suspicious=True)
    out = dec(st)
    rows = {r["client_id"]: r for r in out.clients}
    assert all(r["excluded"] is False for r in rows.values())
    assert sum(out.normalised.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------- client counts
@pytest.mark.parametrize("k", [1, 2, 3, 5, 10, 20])
def test_every_client_count_produces_valid_normalised_weights(k):
    ids = [f"c{i:02d}" for i in range(k)]
    trust = {c: 0.2 + 0.03 * i for i, c in enumerate(ids)}
    probs = {c: (i % 7) / 10 for i, c in enumerate(ids)}
    out, rows = run(trust, probs)
    assert len(out.normalised) == k
    assert sum(out.normalised.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(0.0 <= v <= 1.0 and np.isfinite(v) for v in out.normalised.values())
    if k == 1:
        assert out.normalised[ids[0]] == pytest.approx(1.0)


# ---------------------------------------------------------------- degenerate and boundary values
def test_all_scores_zero_preserves_participation_with_equal_weights():
    out, rows = run({"a": 0.0, "b": 0.0, "c": 0.0}, {"a": 0.5, "b": 0.5, "c": 0.5})
    assert sum(out.normalised.values()) == pytest.approx(1.0)
    assert all(v == pytest.approx(1 / 3) for v in out.normalised.values())
    assert all(r["uniform_fallback"] is True for r in rows.values())
    assert all(np.isfinite(v) for v in out.normalised.values())
    assert out.fallback is False                                  # the round still aggregates


def test_every_probability_at_one_is_also_the_degenerate_case():
    out, rows = run({"a": 0.9, "b": 0.4}, {"a": 1.0, "b": 1.0})
    assert all(r["S_k"] == 0.0 for r in rows.values())
    assert sum(out.normalised.values()) == pytest.approx(1.0)
    assert all(v == pytest.approx(0.5) for v in out.normalised.values())


def test_probabilities_at_the_boundaries_behave():
    out, rows = run({"a": 0.5, "b": 0.5}, {"a": 0.0, "b": 1.0})
    assert rows["a"]["S_k"] == pytest.approx(0.5) and rows["b"]["S_k"] == 0.0
    assert rows["a"]["alpha_k"] == pytest.approx(1.0) and rows["b"]["alpha_k"] == 0.0


def test_trust_at_the_boundaries_behaves():
    out, rows = run({"zero": 0.0, "one": 1.0}, {"zero": 0.2, "one": 0.2})
    assert rows["zero"]["S_k"] == 0.0 and rows["one"]["S_k"] == pytest.approx(0.8)
    assert rows["zero"]["alpha_k"] == 0.0 and rows["one"]["alpha_k"] == pytest.approx(1.0)


# ---------------------------------------------------------------- current-round alignment
def test_the_decision_refuses_trust_or_probabilities_from_another_round():
    dec, st = make_decider({"a": 0.5}, {"a": 0.1}, round_no=4)
    dec.g.predictions[-1]["round"] = 3
    with pytest.raises(RuntimeError, match="round 4"):
        dec(st)
    dec, st = make_decider({"a": 0.5}, {"a": 0.1}, round_no=4)
    dec.t.histories["M5"].rounds[-1]["round"] = 3
    with pytest.raises(RuntimeError):
        dec(st)


def test_the_logged_row_carries_everything_the_later_steps_need():
    out, rows = run({"a": 0.7}, {"a": 0.25})
    r = rows["a"]
    for key in ("client_id", "T", "trust", "p_malicious", "S_k", "alpha_k", "weight"):
        assert key in r, key
    assert r["T"] == 0.7 and r["p_malicious"] == 0.25
    assert r["S_k"] == pytest.approx(0.7 * 0.75)
    assert r["alpha_k"] == r["weight"] == pytest.approx(1.0)


# ---------------------------------------------------------------- the other methods are untouched
def test_the_legacy_methods_keep_their_own_aggregation():
    """Without `proposed`, the decider still applies the capped n_k rule and hard exclusion."""
    dec, st = make_decider({"a": 0.5, "b": 0.5}, {"a": 0.1, "b": 0.1}, n_samples={"a": 10, "b": 10_000})
    legacy = Decider(METHODS["M8"], dec.t, dec.c, dec.g, 0.6, 0.3, cap_factor=2.0)
    out = legacy(st)
    rows = {r["client_id"]: r for r in out.clients}
    assert rows["b"]["n_effective"] == pytest.approx(min(10_000, 2.0 * np.median([10, 10_000])))
    assert rows["a"]["n_effective"] == 10.0
    assert rows["a"]["weight"] != pytest.approx(rows["b"]["weight"])      # size still matters there
    assert "S_k" not in rows["a"]


def test_the_proposed_branch_is_the_only_one_that_changed():
    src = (ROOT / "src/fdia/decision/decider.py").read_text()
    tree = ast.parse(src)
    fns = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_proposed" in fns and "__call__" in fns
    legacy = src[src.index("def __call__"):src.index("def _proposed")]
    assert "n_eff = min(" in legacy and "0.0 if excluded else" in legacy    # untouched legacy rule
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_proposed")
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    for banned in ("n_eff", "cap", "med_n", "exclusion_reason", "variance_excluded"):
        assert banned not in names, banned
    assert "t_k * (1.0 - p_k)" in ast.get_source_segment(src, fn)


def test_fedavg_itself_is_untouched():
    from fdia.fl.aggregation import FedAvgAggregator
    src = inspect.getsource(FedAvgAggregator.aggregate)
    assert "i.n_samples / total" in src                                     # still sample-weighted


# ---------------------------------------------------------------- end to end on the live path
def test_a_live_run_aggregates_with_the_new_rule():
    from fdia.config import load_config
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p9_demo import VOLTAGE, demo_run
    cfg = load_config(ROOT / "config/default.yaml")
    prepared = prepare(cfg, ROOT, write=False)
    measurements = {f"c0{i}": {VOLTAGE: v} for i, v in enumerate([230.0, 231.0, 229.0, 230.0, 195.0])}
    res = demo_run(ROOT, 5, 5, 909, measurements, prepared, None)

    assert sum(c["alpha_k"] for c in res["clients"]) == pytest.approx(1.0, abs=1e-9)
    for c in res["clients"]:
        assert c["S_k"] == pytest.approx(c["trust"] * (1.0 - c["p_malicious"]), abs=1e-12)
        assert c["excluded"] is False and c["exclusion_reasons"] == []
        assert c["n_effective"] is None
    # the same sample count everywhere, so any weight difference comes from trust and probability alone
    assert len({c["n_k"] for c in res["clients"]}) == 1
    by = {c["client_id"]: c for c in res["clients"]}
    assert by["c04"]["alpha_k"] < by["c00"]["alpha_k"]           # the 195 V client is attenuated
