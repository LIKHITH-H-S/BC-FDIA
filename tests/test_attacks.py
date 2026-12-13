"""Tests 4-9: primitives, schedules, coordination, ground truth consistency."""
import dataclasses

import numpy as np
import pytest

from fdia.attacks import primitives as P
from fdia.attacks.client_data import ClientRoundData, _poison, build_client_round
from fdia.attacks.injector import reapply
from fdia.attacks.plan import AttackerSpec
from fdia.pipeline.p0 import build_run
from fdia.seeding import rng
from conftest import ROOT, cfg_for


# 4 ---------------------------------------------------------------------------------------------
def test_scaling_changes_configured_features(prepared):
    sp = prepared.space
    X = prepared.features_raw[prepared.split.train[:50]]
    s = P.draw_scaling(rng(1), cfg_for().attack.scaling)["s"]
    assert 2.0 <= s <= 4.0
    Xs = P.apply_scaling(X, sp.cols, s)
    assert np.allclose(Xs[:, sp.cols], s * X[:, sp.cols])
    untouched = np.setdiff1d(np.arange(X.shape[1]), sp.cols)
    assert untouched.size == 1                                  # Grid Interconnection Status (binary)
    assert np.array_equal(Xs[:, untouched], X[:, untouched])
    nonzero = X[:, sp.cols] != 0
    assert np.all(Xs[:, sp.cols][nonzero] != X[:, sp.cols][nonzero])  # every non-zero attacked value changed


# 5 ---------------------------------------------------------------------------------------------
def test_additive_follows_relative_distribution(prepared):
    cfg = cfg_for().attack.additive
    w = prepared.space.width
    eps = P.draw_additive(rng(2), 200_000, w, cfg)["epsilon"]
    assert np.allclose(eps.mean(axis=0), cfg.mu * w, rtol=0.02)
    assert np.allclose(eps.std(axis=0), cfg.sigma * w, rtol=0.02)
    X = prepared.features_raw[:3]
    out = P.apply_additive(X, prepared.space.cols, eps[:3])
    assert np.allclose(out[:, prepared.space.cols] - X[:, prepared.space.cols], eps[:3])


# 6 ---------------------------------------------------------------------------------------------
def test_stealthy_stays_within_nominal_range(prepared):
    sp = prepared.space
    cfg = cfg_for().attack.stealthy
    X = prepared.features_raw[prepared.split.train]
    d = P.draw_stealthy(rng(3), (len(X),), sp.width, cfg)["delta"]
    assert np.all(np.abs(d) <= cfg.eta * sp.width + 1e-12)
    out = P.apply_stealthy(X, sp.cols, d, sp.lo, sp.hi)
    assert np.all(out[:, sp.cols] >= sp.lo) and np.all(out[:, sp.cols] <= sp.hi)
    for direction, sign in (("up", 1), ("down", -1)):
        dd = P.draw_stealthy(rng(4), (100,), sp.width, cfg.model_copy(update={"direction": direction}))["delta"]
        assert np.all(sign * dd >= 0)


# 7 ---------------------------------------------------------------------------------------------
def _spec(p_on, p_off, phase, start=1, end=30):
    return AttackerSpec("c00", "on_off", "additive", "additive", None, "on_off", p_on, p_off, phase,
                        start, end, {}, 0.0)


def test_on_off_schedule():
    assert [r for r in range(1, 9) if _spec(1, 1, 0).is_active(r)] == [1, 3, 5, 7]
    assert [r for r in range(1, 9) if _spec(1, 1, 1).is_active(r)] == [2, 4, 6, 8]
    assert [r for r in range(1, 10) if _spec(2, 1, 0).is_active(r)] == [1, 2, 4, 5, 7, 8]
    assert [r for r in range(1, 12) if _spec(1, 1, 0, start=4, end=9).is_active(r)] == [4, 6, 8]


def test_on_off_run_schedule_and_injection_agree(prepared):
    art = build_run(cfg_for("D_on_off"), ROOT, prepared, write=False)
    for c in art.ground_truth["clients"]:
        if c["is_malicious"]:
            s = c["schedule"]
            assert (s["p_on"], s["p_off"]) == (1, 1)
            expect = [r for r in range(1, 31) if (r - 1 - s["phase"]) % 2 < 1]
            assert c["active_rounds"] == expect


# 8 ---------------------------------------------------------------------------------------------
def test_coordinated_members_share_parameters_but_differ_with_jitter(prepared):
    cfg = cfg_for("C_coordinated")
    art = build_run(cfg, ROOT, prepared, write=False)
    members = [art.plan.attackers[c] for c in sorted(art.plan.attackers)]
    assert len(members) == 4 and len({m.group_id for m in members}) == 1
    assert all(m.params == members[0].params for m in members)      # one shared draw
    assert all(m.jitter == 0.01 for m in members)
    X = prepared.features_raw[prepared.split.train[:20]]
    sp = prepared.space
    poisoned = [P.apply_jitter(_poison(X, m, sp, cfg, rng(9)), sp.cols, rng(10 + i), m.jitter, sp.width)
                for i, m in enumerate(members)]
    assert not np.array_equal(poisoned[0], poisoned[1])              # not byte-identical with jitter
    no_jit = [P.apply_jitter(_poison(X, m, sp, cfg, rng(9)), sp.cols, rng(10 + i), 0.0, sp.width)
              for i, m in enumerate(members)]
    assert np.array_equal(no_jit[0], no_jit[1])                      # identical when jitter disabled
    assert np.max(np.abs(poisoned[0] - no_jit[0])) < 0.1 * sp.width.max()   # jitter is small


# 9 ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", ["A_single", "B_independent", "C_coordinated", "D_on_off", "E_stealthy"])
def test_ground_truth_matches_injected_client_records(prepared, scenario):
    cfg = cfg_for(scenario)
    art = build_run(cfg, ROOT, prepared, write=False)
    gt_rounds = {r["round"]: {c["client_id"]: c for c in r["clients"]} for r in art.ground_truth["rounds"]}
    for cid, base in art.bases.items():
        for r in range(1, 7):
            data, prov = build_client_round(base, r, art.plan, prepared.space, prepared.ranges, cfg, art.seeds.attack)
            g = gt_rounds[r][cid]
            n_poison = int((prov.source == "poison").sum())
            assert g["active"] == art.plan.is_active(cid, r)
            assert g["injected_count"] == prov.injected_count == n_poison
            assert g["label_concealment"] == prov.label_concealment
            assert np.all(data.y[prov.source == "poison"] == 0)          # concealed labels
            assert np.all(data.y[prov.source == "example"] == 1)         # labelled FDIA examples
            assert np.all(data.y[prov.source == "base"] == 0)
            if not g["active"]:
                assert n_poison == 0
    malicious = {c["client_id"] for c in art.ground_truth["clients"] if c["is_malicious"]}
    assert malicious == set(art.plan.attackers)


def test_labelled_examples_reproduce_from_recorded_params(prepared):
    art = build_run(cfg_for("clean"), ROOT, prepared, write=False)
    for b in list(art.bases.values())[:3]:
        for src, prim, p, xe in zip(b.example_source_idx, b.example_primitives, b.example_params, b.X_examples_raw):
            assert np.allclose(reapply(prepared.features_raw[src], prim, p, prepared.space), xe)


@pytest.mark.parametrize("name", ["val", "test"])
def test_eval_set_labels_match_injection(prepared, name):
    es = prepared.eval_sets[name]
    feats = prepared.unique.feature_columns
    X = es.records[feats].to_numpy(float)
    for row, x, g in zip(es.records.itertuples(index=False), X, es.ground_truth):
        base = prepared.features_raw[g["base_row_index"]]
        assert row.record_id == g["record_id"] and row.y == g["y"]
        if g["y"] == 0:
            assert np.array_equal(x, base) and g["primitive"] is None
        else:
            assert not np.array_equal(x, base)
            assert np.allclose(reapply(base, g["primitive"], g["params"], prepared.space), x)
    assert int(es.records.in_balanced_subset.sum()) == 300
    assert es.records.loc[es.records.in_balanced_subset & (es.records.y == 1), "primitive"].value_counts().to_dict() == \
        {"scaling": 50, "additive": 50, "stealthy": 50}
    assert set(es.records.base_row_index) == set(getattr(prepared.split, name).tolist())


def test_falsify_all_keeps_labels(prepared):
    cfg = cfg_for("A_single", **{"attack.mode": "falsify_all"})
    art = build_run(cfg, ROOT, prepared, write=False)
    cid = next(iter(art.plan.attackers))
    base = art.bases[cid]
    data, prov = build_client_round(base, 1, art.plan, prepared.space, prepared.ranges, cfg, art.seeds.attack)
    assert prov.injected_count == len(data.y) and not prov.label_concealment
    assert int(data.y.sum()) == len(base.example_source_idx)            # labels unchanged
    gt_r1 = {c["client_id"]: c for c in art.ground_truth["rounds"][0]["clients"]}
    assert gt_r1[cid]["injected_count"] == len(data.y)


def test_client_round_data_carries_no_attack_information():
    fields = {f.name for f in dataclasses.fields(ClientRoundData)}
    assert fields == {"client_id", "round", "X", "y", "n_samples"}
