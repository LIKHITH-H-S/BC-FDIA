"""Phase P5 tests: integrated pipeline, aggregation ordering, invariance, leakage, method isolation, reproducibility."""
import ast
import dataclasses
import json
from collections import OrderedDict

import numpy as np
import pytest
import torch

from fdia.decision.methods import METHODS
from fdia.fl.aggregation import FedAvgAggregator, weighted_aggregate, AggregationInput
from fdia.fl.model import state_sha256
from fdia.fl.server import FederatedServer, RoundState
from fdia.pipeline.p4 import load_models
from fdia.pipeline.p5 import build_components, run_p5
from fdia.pipeline import p5 as p5mod
from fdia.pipeline.p5_matrix import FRACTIONS, LOO, M18, SHIFTED, TEST, jobs
from conftest import ROOT, cfg_for

CAL = {"trust.calibration_file": "results/calibration/K10_iid_p4.json",
       "coordination.calibration_file": "results/calibration/coordination_K10_iid_p4.json"}
pytestmark = pytest.mark.skipif(not (ROOT / CAL["trust.calibration_file"]).exists() or
                                not (ROOT / "results/p4/gnn/M8/model.pt").exists(),
                                reason="needs the frozen P4 calibration and GNN artifacts")


@pytest.fixture(scope="module")
def models():
    return load_models(ROOT / "results/p4/gnn")


def cfg5(scenario, method, rounds=4, seed=100, **kw):
    return cfg_for(scenario, **{**CAL, "method.name": method, "seeds.run_seed": seed, "fl.rounds": rounds,
                                "fl.save_updates": False, "fl.save_global_models": False, **kw})


def strip(m):
    m = json.loads(json.dumps(m))
    m["cost"].pop("seconds_total"); m["cost"].pop("seconds_per_round")
    return m


# ------------------------------------------------------------------------------------------ aggregation rule
def _states(k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    before = OrderedDict(w=torch.randn(4, 3, generator=g), b=torch.randn(3, generator=g))
    sts = [(f"c{i}", OrderedDict((n, v + 0.1 * torch.randn(v.shape, generator=g)) for n, v in before.items()))
           for i in range(k)]
    return before, sts


def test_weighted_aggregate_equals_update_form_and_fallback_keeps_previous():
    before, sts = _states()
    w = {"c0": 2.0, "c1": 0.0, "c2": 1.0}
    agg = weighted_aggregate(before, sts, w, False)
    for n in before:
        exp = before[n].double() + sum(w[c] / 3.0 * (s[n].double() - before[n].double()) for c, s in sts)
        assert torch.allclose(agg.state[n].double(), exp, atol=1e-6)
    assert agg.weights == {"c0": 2 / 3, "c1": 0.0, "c2": 1 / 3} and agg.participants == ["c0", "c2"]
    fb = weighted_aggregate(before, sts, {c: 0.0 for c, _ in sts}, True)
    assert state_sha256(fb.state) == state_sha256(before) and set(fb.weights.values()) == {0.0}


def test_m1_weights_equal_fedavg():
    before, sts = _states(seed=1)
    n = {"c0": 70, "c1": 35, "c2": 105}
    a = weighted_aggregate(before, sts, n, False)
    f = FedAvgAggregator().aggregate([AggregationInput(c, n[c], s) for c, s in sts], reference=before)
    assert a.weights == pytest.approx(f.weights, abs=0) and state_sha256(a.state) == state_sha256(f.state)


def test_method_registry_matches_spec():
    assert list(METHODS)[:8] == M18 and set(LOO) <= set(METHODS)
    t = {m: (s.trust, s.signal, s.coordination, s.gnn, s.cap_n) for m, s in METHODS.items()}
    assert t["M1"] == (None, "one", False, None, False) and t["M2"] == ("M2", "T", False, None, False)
    assert t["M3"] == ("M3", "T_cur", False, None, True) and t["M4"] == ("M4", "T_mem", False, None, True)
    assert t["M5"] == ("M5", "T_mem", False, None, True) and t["M6"] == ("M5", "T_mem", True, None, True)
    assert t["M7"] == ("M5", "T_mem", False, "M7", True) and t["M8"] == ("M5", "T_mem", True, "M8", True)
    assert t["M8-no_gnn"] == t["M6"] and t["M8-no_coord_features"] == ("M5", "T_mem", True, "M7", True)


# ------------------------------------------------------------------------------------------ ordering
class ReversedServer(FederatedServer):
    """Deliberately wrong order: aggregate (FedAvg of everyone) first, score afterwards."""

    def run_round(self, r, clients, train_seed, pre_aggregation=()):
        before = self.global_model.state()
        ups = [c.local_update(self.global_model.state(), self.global_model.module, r, train_seed)
               for c in sorted(clients, key=lambda c: c.client_id)]
        agg = self.aggregator.aggregate([AggregationInput(u.client_id, u.n_samples, u.state) for u in ups],
                                        reference=before)
        self.global_model.load(agg.state)
        st = RoundState(r, before, ups, agg, self.global_model.state(), 0.0)
        for h in pre_aggregation:
            h(st)
        st.decision = self.decider(st)
        return st


def _expected_after(rd, states):
    by = dict(states)
    ordered = [(c["client_id"], by[c["client_id"]]) for c in rd["clients"]]
    return weighted_aggregate(rd["_before"], ordered, {c["client_id"]: c["a_k"] for c in rd["clients"]},
                              rd["fallback_previous_model"]).state


def _capture_run(cfg, prepared, models, server_cls=None, monkeypatch=None):
    import fdia.fl.runner as fr
    seen = []
    real = fr.FederatedServer
    cls = server_cls or real

    class Spy(cls):
        def run_round(self, r, clients, train_seed, pre_aggregation=()):
            st = super().run_round(r, clients, train_seed, pre_aggregation)
            seen.append(st)
            return st
    monkeypatch.setattr(fr, "FederatedServer", Spy)
    out = run_p5(cfg, ROOT, prepared, models, None, "test")
    monkeypatch.setattr(fr, "FederatedServer", real)
    return out, seen


def check_scored_before_aggregation(out, seen):
    """The attacker excluded in round r must have zero influence on the aggregate of round r."""
    excluded_attacker_rounds = 0
    att = {c["client_id"] for c in out["gt"]["clients"] if c["is_malicious"]}
    for st, rd in zip(seen, out["ledger"]):
        assert rd["global_sha256_before"] == state_sha256(st.global_before)
        states = [(u.client_id, u.state) for u in st.updates]
        exp = _expected_after({**rd, "_before": st.global_before}, states)
        if state_sha256(exp) != state_sha256(st.global_after):
            return False
        excluded_attacker_rounds += len(att & set(rd["excluded"]))
    assert excluded_attacker_rounds > 0                    # the check is discriminative only with exclusions
    return True


def test_update_is_scored_before_it_contributes(prepared, models, monkeypatch):
    out, seen = _capture_run(cfg5("A_single", "M3", rounds=3), prepared, models, monkeypatch=monkeypatch)
    assert check_scored_before_aggregation(out, seen)
    for st, d in zip(seen, out["decisions"]):              # the decider saw round r scores and the old model
        assert d.round == st.round
    # the same check FAILS for a server that aggregates first and scores afterwards
    out_r, seen_r = _capture_run(cfg5("A_single", "M3", rounds=3), prepared, models, ReversedServer, monkeypatch)
    assert not check_scored_before_aggregation(out_r, seen_r)


def test_decider_refuses_scores_from_another_round(prepared, models):
    cfg = cfg5("A_single", "M5", rounds=2)
    spec, hooks, decider, (tobs, _, _), _ = build_components(cfg, ROOT, prepared, "x", models)
    st = RoundState(7, {}, [], None, None, 0.0)
    tobs.histories["M5"].add(6, [])
    with pytest.raises(RuntimeError, match="before the decision"):
        decider(st)


# ------------------------------------------------------------------------------------------ invariance / GT
def _replay(cfg, prepared, models, seen, rename=None, shuffle_seed=None):
    """Feed recorded round updates through a FRESH server-side pipeline (no plan, no ground truth)."""
    spec, hooks, decider, obs, _ = build_components(cfg, ROOT, prepared, "replay", models)
    rename = rename or {}
    out = []
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    for st in seen:
        ups = [dataclasses.replace(u, client_id=rename.get(u.client_id, u.client_id)) for u in st.updates]
        if rng is not None:
            ups = [ups[i] for i in rng.permutation(len(ups))]
        pend = RoundState(st.round, st.global_before, ups, None, None, 0.0)
        for h in hooks:
            h.on_round_state(pend)
        d = decider(pend)
        by = {u.client_id: u for u in ups}
        agg = weighted_aggregate(st.global_before, [(c, by[c].state) for c in d.order], d.weights, d.fallback)
        out.append((d, state_sha256(agg.state)))
    return out


def _canon(d, inv):
    return {inv.get(c["client_id"], c["client_id"]): {k: c[k] for k in (
        "trust", "T_cur", "T_mem", "z", "trust_variance", "stability", "reliability", "coordination",
        "p_malicious", "excluded", "exclusion_reasons", "status", "a_k", "weight")} for c in d.clients}


@pytest.fixture(scope="module")
def m8_run(prepared, models):
    import fdia.fl.runner as fr
    mp_ = pytest.MonkeyPatch()
    out, seen = _capture_run(cfg5("C_coordinated", "M8", rounds=5), prepared, models, monkeypatch=mp_)
    mp_.undo()
    return out, seen


def test_replay_without_ground_truth_reproduces_run(prepared, models, m8_run):
    out, seen = m8_run
    rep = _replay(cfg5("C_coordinated", "M8", rounds=5), prepared, models, seen)
    for (d, sha), d0, rd in zip(rep, out["decisions"], out["ledger"]):
        assert _canon(d, {}) == _canon(d0, {})
        assert sha == rd["global_sha256_after"]


def test_client_renaming_and_reordering_change_nothing(prepared, models, m8_run):
    out, seen = m8_run
    ids = sorted(u.client_id for u in seen[0].updates)
    rename = {c: f"zz{9 - i:02d}" for i, c in enumerate(ids)}        # reverses the alphabetical order
    inv = {v: k for k, v in rename.items()}
    base = _replay(cfg5("C_coordinated", "M8", rounds=5), prepared, models, seen)
    for variant in (dict(rename=rename), dict(shuffle_seed=3), dict(rename=rename, shuffle_seed=11)):
        moved = _replay(cfg5("C_coordinated", "M8", rounds=5), prepared, models, seen, **variant)
        for (d0, s0), (d1, s1) in zip(base, moved):
            a, b = _canon(d0, {}), _canon(d1, inv if "rename" in variant else {})
            for c in a:                                               # coordination group ids are round-scoped
                for x in (a[c], b[c]):
                    if x["coordination"]:
                        x["coordination"] = {k: v for k, v in x["coordination"].items() if k != "group_id"}
            assert a == b
            assert s0 == s1                                           # final aggregate bit-identical


def test_ground_truth_labels_do_not_reach_detectors(prepared, models, monkeypatch):
    cfg = cfg5("C_coordinated", "M8", rounds=3)
    real = p5mod.build_ground_truth
    a = run_p5(cfg, ROOT, prepared, models, None, "t")

    def flipped(*args, **kw):
        gt = real(*args, **kw)
        for c in gt["clients"]:
            c["is_malicious"] = not c["is_malicious"]
        return gt
    monkeypatch.setattr(p5mod, "build_ground_truth", flipped)
    b = run_p5(cfg, ROOT, prepared, models, None, "t")
    assert a["ledger"] == b["ledger"]                                 # detector outputs unchanged
    assert a["metrics"]["client_level"]["attackers"] != b["metrics"]["client_level"]["attackers"]


LABEL_BEARING = ("attacks", "ground_truth", "plan", "eval", "ledger", "data.split", "eval_sets")


def test_decision_modules_import_nothing_label_bearing():
    files = list((ROOT / "src/fdia/decision").glob("*.py")) + [ROOT / "src/fdia/ordering.py",
                                                               ROOT / "src/fdia/fl/canonical.py",
                                                               ROOT / "src/fdia/fl/aggregation.py",
                                                               ROOT / "src/fdia/fl/server.py"]
    for f in files:
        mods = {n.module or "" for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.ImportFrom)}
        assert not [m for m in mods if any(x in m for x in LABEL_BEARING)], f
        assert "is_malicious" not in f.read_text()


# ------------------------------------------------------------------------------------------ equivalences
def test_gnn_disabled_reproduces_pre_gnn_method(prepared, models):
    a = run_p5(cfg5("C_coordinated", "M6", rounds=5), ROOT, prepared, models, None, "t")
    b = run_p5(cfg5("C_coordinated", "M8-no_gnn", rounds=5), ROOT, prepared, models, None, "t")
    assert a["meta"]["final_global_model_sha256"] == b["meta"]["final_global_model_sha256"]
    strip_m = lambda L: [{k: v for k, v in r.items() if k not in ("run_id", "method")} for r in L]
    assert strip_m(a["ledger"]) == strip_m(b["ledger"])


def test_method_isolation_uses_only_intended_components(prepared, models):
    allowed = {"M1": set(), "M2": set(), "M3": {"T_cur_below_T_min"}, "M4": {"T_mem_below_T_min"},
               "M5": {"T_mem_below_T_min", "variance_above_tau_var"},
               "M6": {"T_mem_below_T_min", "variance_above_tau_var", "coordinated"},
               "M7": {"T_mem_below_T_min", "variance_above_tau_var", "gnn_p_at_or_above_p_thr"},
               "M8": {"T_mem_below_T_min", "variance_above_tau_var", "coordinated", "gnn_p_at_or_above_p_thr"}}
    h1 = None
    for m in M18:
        out = run_p5(cfg5("A_single", m, rounds=3), ROOT, prepared, models, None, "t")
        tobs, cobs, gobs = out["observers"]
        spec = METHODS[m]
        assert (tobs is not None) == spec.needs_trust and (gobs is not None) == bool(spec.gnn)
        assert (cobs is not None) == spec.needs_coordination_observer
        reasons = {x for rd in out["ledger"] for c in rd["clients"] for x in c["exclusion_reasons"]}
        assert reasons <= allowed[m], (m, reasons)
        for rd in out["ledger"]:
            for c in rd["clients"]:
                assert (c["p_malicious"] is None) == (spec.gnn is None)
                if m == "M1":
                    assert c["trust"] == 1.0 and c["n_effective"] == c["n_k"]
        if m == "M2":
            for rd in out["ledger"]:
                tot = sum(c["T"] * c["n_k"] for c in rd["clients"])
                assert [c["weight"] for c in rd["clients"]] == pytest.approx([c["T"] * c["n_k"] / tot
                                                                              for c in rd["clients"]], rel=1e-12)
        # paired design: identical round-1 updates and attacker set for every method
        sig = (tuple(sorted((c["client_id"], c["update_sha256"]) for c in out["ledger"][0]["clients"])),
               tuple(out["metrics"]["client_level"]["attackers"]))
        h1 = h1 or sig
        assert sig == h1


def test_all_excluded_keeps_previous_model(prepared, models, tmp_path):
    doc = json.loads((ROOT / CAL["trust.calibration_file"]).read_text())
    doc["methods"]["M3"]["selected"]["T_min"] = 2.0                  # impossible bar: everyone excluded
    f = tmp_path / "cal.json"
    f.write_text(json.dumps(doc))
    out = run_p5(cfg5("A_single", "M3", rounds=2, **{"trust.calibration_file": str(f)}), ROOT, prepared, models,
                 None, "t")
    assert all(rd["fallback_previous_model"] and rd["all_excluded"] for rd in out["ledger"])
    assert all(rd["global_sha256_before"] == rd["global_sha256_after"] for rd in out["ledger"])
    assert out["metrics"]["client_level"]["fallback_rounds"] == 2


def test_n_k_cap_is_applied_for_rule_c(prepared, models):
    out = run_p5(cfg5("A_single", "M5", rounds=2, **{"partition.mode": "non_iid",
                                                     "trust.calibration_file": "results/calibration/K10_non_iid_p4.json",
                                                     "coordination.calibration_file":
                                                         "results/calibration/coordination_K10_non_iid_p4.json"}),
                 ROOT, prepared, models, None, "t")
    for rd in out["ledger"]:
        med = float(np.median([c["n_k"] for c in rd["clients"]]))
        for c in rd["clients"]:
            assert c["n_effective"] == min(c["n_k"], 2 * med)


# ------------------------------------------------------------------------------------------ reproducibility / leakage
def test_p5_run_is_reproducible_and_seed_sensitive(prepared, models, tmp_path):
    a = run_p5(cfg5("D_on_off", "M8", rounds=4), ROOT, prepared, models, tmp_path / "a", "t")
    b = run_p5(cfg5("D_on_off", "M8", rounds=4), ROOT, prepared, models, tmp_path / "b", "t")
    assert strip(a["metrics"]) == strip(b["metrics"]) and a["ledger"] == b["ledger"]
    rid = a["meta"]["run_id"]
    for f in ("rounds.json", "ground_truth.json", "meta.json"):
        assert (tmp_path / "a" / rid / f).read_bytes() == (tmp_path / "b" / rid / f).read_bytes()
    c = run_p5(cfg5("D_on_off", "M8", rounds=4, seed=101), ROOT, prepared, models, None, "t")
    assert c["meta"]["final_global_model_sha256"] != a["meta"]["final_global_model_sha256"]


def test_p5_refuses_non_test_roles(prepared, models):
    with pytest.raises(ValueError, match="test-role"):
        run_p5(cfg5("A_single", "M5", seed=30, **{"run.role": "validation"}), ROOT, prepared, models, None, "t")


def test_matrix_uses_only_test_seeds_and_frozen_inputs():
    seeds = {j["seed"] for s in ("main", "scale", "majority", "loo", "sensitivity") for j in jobs(s)}
    assert seeds == set(TEST) and {j["seed"] for j in jobs("shifted")} == set(SHIFTED)
    assert {j["role"] for j in jobs("shifted")} == {"shifted_test"}
    assert not (seeds & (set(range(0, 40)) | set(range(200, 220))))
    for v in ("M7", "M8"):
        th = json.loads((ROOT / f"results/p4/gnn/{v}/threshold.json").read_text())
        assert th["selected_on"] == "validation seeds only"
    for f in ("K10_iid_p4.json", "K10_non_iid_p4.json"):
        doc = json.loads((ROOT / "results/calibration" / f).read_text())
        assert doc["uses_test_data"] is False and doc["seeds"] == list(range(200, 220))
    main = jobs("main")
    assert len(main) == 1280 and {j["fraction"] for j in main if j["scenario"] == "E_stealthy"} == set(FRACTIONS)
    assert len(jobs("shifted")) == 480 and len(jobs("loo")) == 310 and len(jobs("sensitivity")) == 70


def test_ledger_record_has_required_fields(m8_run):
    out, _ = m8_run
    need = {"run_id", "method", "round", "client_ids", "global_sha256_before", "global_sha256_after",
            "coordination_groups", "eligible", "excluded", "clients", "fallback_previous_model"}
    for rd in out["ledger"]:
        assert need <= set(rd)
        for c in rd["clients"]:
            assert {"client_id", "trust", "T_mem", "coordination", "p_malicious", "excluded", "exclusion_reasons",
                    "a_k", "weight", "update_sha256", "status"} <= set(c)
        assert sum(c["weight"] for c in rd["clients"]) == pytest.approx(0.0 if rd["fallback_previous_model"] else 1.0)


def test_all_runs_share_one_evaluation_set():
    """Regression (found by the P5 reproducibility audit): evaluation sets must not depend on the scenario overlay."""
    from fdia.pipeline.p0 import prepare
    from fdia.pipeline.p5_matrix import base_cfg, canonical_prepared
    can = canonical_prepared(ROOT, 10, "iid")
    shifted_cfg = base_cfg(ROOT, "C_coordinated", 105, "shifted_test", 10, "iid", {})
    naive = prepare(shifted_cfg, ROOT, write=False)
    default = prepare(cfg_for(), ROOT, write=False)
    sha = lambda p: {k: v["ground_truth_sha256"] for k, v in p.eval_files.items()}
    assert sha(can) == sha(default)
    assert sha(naive) != sha(can)          # what the first shifted runs wrongly used; the matrix no longer does


# ------------------------------------------------------------- final architectural verification (P5 sign-off)
SCENARIOS = ["clean", "A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy", "F_majority"]


def test_server_reference_is_isolated_from_the_main_m1_m8_experiment(prepared, models):
    """The trusted server-reference model (25 clean + 25 injected validation records) is a majority-attack
    reference experiment only. It must never touch the approved M1-M8 comparison."""
    from fdia.config import config_hash, load_config
    from fdia.fl.reference import ServerReference, server_records
    from fdia.pipeline.p5_matrix import cal_overrides, job_cfg, jobs
    from fdia.trust.thresholds import load_thresholds

    # (a) median is the default, and no scenario overlay (incl. F and shifted) turns it on
    assert load_config(ROOT / "config/default.yaml").trust.reference == "median"
    for sc in SCENARIOS:
        assert load_config(ROOT / "config/default.yaml", [ROOT / f"config/scenarios/{sc}.yaml"]).trust.reference == "median"
    assert load_config(ROOT / "config/default.yaml", [ROOT / "config/scenarios/C_coordinated.yaml",
                                                      ROOT / "config/scenarios/shifted.yaml"],
                       {"seeds.run_seed": 105}).trust.reference == "median"

    # (b) only the majority set ever requests it, and only for scenario F
    for s in ("main", "shifted", "scale", "loo", "sensitivity"):
        assert {j["reference"] for j in jobs(s)} == {"median"}, s
    srv = [j for j in jobs("majority") if j["reference"] == "server"]
    assert {j["scenario"] for j in srv} == {"F_majority"} and {j["K"] for j in srv} == {5, 10}
    assert {j["method"] for j in srv} == set(M18[1:])            # M2-M8; M1 has no reference to swap

    # (c) resolved main configs keep the median reference, and the overrides carry no reference key
    cal = cal_overrides(ROOT, 10, "iid", "median", "main")
    assert "trust.reference" not in cal
    job = {"set": "main", "method": "M8", "scenario": "C_coordinated", "seed": 100, "K": 10, "partition": "iid",
           "fraction": None, "role": "test", "reference": "median", "setting": "main"}
    for m in METHODS:
        assert job_cfg(ROOT, {**job, "method": m}, cal).trust.reference == "median", m

    # (d) no main method installs the hook or reads a single validation record for it
    for m in M18:
        spec, hooks, dec, obs, info = build_components(cfg5("C_coordinated", m), ROOT, prepared, "x", models)
        assert not any(isinstance(h, ServerReference) for h in hooks), m
        assert "server_reference_records" not in info, m

    # (e) functional: reference_delta stays None for every round of a main run, so trust, coordination, GNN
    #     features and the gate all fall back to the median reference
    mp_ = pytest.MonkeyPatch()
    out, seen = _capture_run(cfg5("C_coordinated", "M8", rounds=3), prepared, models, monkeypatch=mp_)
    mp_.undo()
    assert [st.reference_delta for st in seen] == [None, None, None]

    # (f) the hook IS installed for the F server-reference runs, from validation records only
    srv_cfg = cfg5("F_majority", "M8", **{"trust.reference": "server",
                                          "trust.calibration_file": "results/calibration/K10_iid_p5_server.json",
                                          "coordination.density_threshold": 0.7,
                                          "coordination.persistence_pi": 1.0})
    spec, hooks, dec, obs, info = build_components(srv_cfg, ROOT, prepared, "x", models)
    assert isinstance(hooks[1], ServerReference) and len(info["server_reference_records"]) == 50
    X, y, ids = server_records(prepared, srv_cfg)
    assert int((y == 0).sum()) == 25 and int((y == 1).sum()) == 25
    val = set(prepared.eval_sets["val"].records.record_id)
    assert set(ids) <= val and not (set(ids) & set(prepared.eval_sets["test"].records.record_id))

    # (g) separate experiment identifier, and calibration files cannot be swapped in either direction
    med_cfg = job_cfg(ROOT, job, cal)
    assert config_hash(med_cfg) != config_hash(srv_cfg)
    srv_cal = cal_overrides(ROOT, 10, "iid", "server", "main")
    assert srv_cal["trust.reference"] == "server" and "_server" in srv_cal["trust.calibration_file"]
    for c, f in ((med_cfg, srv_cal["trust.calibration_file"]), (srv_cfg, cal["trust.calibration_file"])):
        with pytest.raises(ValueError, match="calibration"):
            load_thresholds(ROOT / f, c)


@pytest.mark.skipif(not (ROOT / "results/p5/index/main.jsonl").exists(), reason="needs the stored P5 matrix")
def test_stored_matrix_confirms_reference_and_order_isolation():
    """Evidence from the recorded runs themselves (meta.json = the resolved config each run executed).

    This reads the stored run tree. The submission package ships only the demonstration runs, so when the
    majority set's server-reference runs are not present the full-matrix assertions cannot be evaluated and
    the test skips rather than asserting against a subset. In the complete repository it runs in full."""
    import glob
    from collections import defaultdict
    from pathlib import Path
    metas = glob.glob(str(ROOT / "results/p5/runs/*/*/meta.json"))
    if len(metas) < 2570:
        pytest.skip(f"needs the complete stored P5 matrix; {len(metas)} of 2570 run directories present "
                    f"(expected inside the submission package, which ships the demonstration runs only)")
    per_set, cells = defaultdict(set), defaultdict(set)
    hook_sets = set()
    for f in metas:
        m = json.loads(Path(f).read_text())
        per_set[m["set"]].add(m["reference"])
        assert m["trust_parameters"]["reference"] == m["reference"]
        assert ("server_reference_records" in m) == (m["reference"] == "server"), f
        if m["reference"] == "server":
            hook_sets.add((m["set"], m["scenario"]))
        key = (m["set"], m["scenario"], m["seed"], m["num_clients"], m["partition"], m["attacker_fraction"],
               m["setting"])
        cells[key].add(tuple(m["canonical_client_order"]))
    for s in ("main", "shifted", "scale", "loo", "sensitivity"):
        assert per_set[s] == {"median"}, (s, per_set[s])
    assert hook_sets == {("majority", "F_majority")}
    # one canonical order per experiment cell, shared by every method and both reference modes
    assert all(len(v) == 1 for v in cells.values())
    assert sum(1 for v in cells.values() for o in v if list(o) == sorted(o)) == 0   # content-defined, not by id


def test_canonical_order_depends_only_on_round1_update_content(prepared, models, m8_run):
    """The order is fixed by the round-1 update bytes, before any method-specific processing."""
    from fdia.fl.canonical import CanonicalOrder
    from fdia.fl.model import tensor_sha256
    out, seen = m8_run

    # (a) it is the first hook, so it runs before the server reference, trust, coordination and the GNN
    for m in M18:
        spec, hooks, dec, obs, info = build_components(cfg5("C_coordinated", m), ROOT, prepared, "x", models)
        assert isinstance(hooks[0], CanonicalOrder)
        assert [type(h).__name__ for h in hooks[1:]] == [n for n, on in
                                                         (("TrustObserver", spec.needs_trust),
                                                          ("CoordinationObserver", spec.needs_coordination_observer),
                                                          ("GNNInferenceObserver", bool(spec.gnn))) if on]

    # (b) it is exactly "sort by the hash of the round-1 delta, ties by client id", and it ignores everything else
    co = CanonicalOrder()
    st = RoundState(1, seen[0].global_before, list(seen[0].updates), None, None, 0.0)
    co.on_round_state(st)
    by = {u.client_id: u for u in st.updates}
    assert co.order == sorted(by, key=lambda c: (tensor_sha256(by[c].delta), c))
    assert co.order != sorted(by)                                  # not the alphabetical order
    assert st.decision is None and st.aggregation is None and st.reference_delta is None

    # (c) frozen at round 1: later rounds keep it, even where re-deriving it from their own updates would differ
    recomputed_differs = False
    for later in seen[1:]:
        st2 = RoundState(later.round, later.global_before, list(later.updates), None, None, 0.0)
        co.on_round_state(st2)
        assert st2.canonical[0] == co.order
        by2 = {u.client_id: u for u in st2.updates}
        recomputed_differs |= co.order != sorted(by2, key=lambda c: (tensor_sha256(by2[c].delta), c))
    assert recomputed_differs                                      # so the freeze is observable, not vacuous
    assert [rd["client_ids"] for rd in out["ledger"]] == [co.order] * len(out["ledger"])

    # (d) identical for every method on the same cell (paired design: same round-1 updates)
    orders = {}
    for m in M18:
        o = run_p5(cfg5("C_coordinated", m, rounds=1), ROOT, prepared, models, None, "verify")
        orders[m] = tuple(o["meta"]["canonical_client_order"])
    assert len(set(orders.values())) == 1, orders

    # (e) the module reads no method id, label, trust, coordination, GNN or aggregation value
    tree = ast.parse((ROOT / "src/fdia/fl/canonical.py").read_text())
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert attrs <= {"updates", "canonical", "client_id", "delta", "order"}, attrs
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
            {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
            {a for n in ast.walk(tree) for a in ([n.name] if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else [])}
    for forbidden in ("method", "is_malicious", "trust", "T_mem", "coord", "coordination", "gnn", "p_malicious",
                      "aggregation", "decision", "weights", "label", "ground_truth"):
        hits = [x for x in names | attrs if forbidden in x.lower()]
        assert not hits, (forbidden, hits)
