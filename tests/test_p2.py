"""Phase P2 tests: trust methods M2–M5, reliability, calibration, leakage, integration, reproducibility."""
import ast
import hashlib
import inspect
import json
import shutil

import numpy as np
import pytest
import torch

from fdia.fl.model import state_sha256
from fdia.fl.runner import ExperimentRunner
from fdia.pipeline.p2 import run_calibration, run_trust
from fdia.trust.engine import Thresholds, TrustEngine, population_variance, stability_of
from fdia.trust.observer import TrustObserver
from fdia.trust.robust import distances_to, median_reference, robust_deviation, robust_z
from fdia.trust.thresholds import load_thresholds
from conftest import ROOT, cfg_for

TH = Thresholds(T_min=0.3, T_susp=0.4, tau_var=0.02, tau_var_susp=0.01)


def eng(method, th=TH, window="all", r_min=3, alpha=0.7):
    return TrustEngine(method, 1.4826, 1e-8, alpha, window, r_min, th)


def deltas(seed=0, k=6, p=20, outlier=None, scale=5.0):
    g = np.random.default_rng(seed)
    D = g.normal(0, 0.1, size=(k, p))
    if outlier is not None:
        D[outlier] += scale
    return D


IDS6 = [f"c{i:02d}" for i in range(6)]


# ------------------------------------------------------------------------------------------- M2
def test_m2_median_reference_distance_and_formula():
    D = deltas(1)
    ref = median_reference(D)
    assert np.allclose(ref, np.median(D, axis=0))
    d = distances_to(D, ref)
    assert np.allclose(d, np.sqrt(((D - ref) ** 2).sum(axis=1)))
    recs = eng("M2").observe(1, IDS6, D)
    assert all(r["T"] == pytest.approx(1 / (1 + dk), abs=0) for r, dk in zip(recs, d))
    assert all(r["T_cur"] is None and r["T_mem"] is None and r["trust_variance"] is None for r in recs)


def test_m2_weights_and_update_forms_agree():
    g = np.random.default_rng(3)
    w0 = g.normal(size=30)
    W = w0 + g.normal(size=(5, 30))
    D = W - w0
    assert np.allclose(np.linalg.norm(W - np.median(W, axis=0), axis=1), distances_to(D, median_reference(D)))


def test_m2_identical_updates_give_maximum_trust_and_never_exclude():
    same = np.tile(np.arange(10.0), (5, 1))
    assert all(r["T"] == 1.0 for r in eng("M2").observe(1, IDS6[:5], same))
    recs = eng("M2").observe(1, IDS6, deltas(outlier=2, scale=100))
    assert all(r["excluded"] is False and r["exclusion_reason"] is None for r in recs)
    assert recs[2]["T"] < 0.01


# ------------------------------------------------------------------------------------------- M3
def test_robust_z_matches_documented_formula():
    d = np.array([1.0, 2.0, 2.5, 3.0, 10.0])
    rd = robust_z(d, 1.4826, 1e-8)
    med = np.median(d)
    mad = np.median(np.abs(d - med))
    assert rd.median == med and rd.mad == mad
    assert np.allclose(rd.z, (d - med) / (1.4826 * mad + 1e-8))
    assert not rd.zero_mad


def test_zero_mad_handling():
    same = np.tile(np.linspace(0, 1, 8), (5, 1))
    rd = robust_deviation(same, 1.4826, 1e-8)
    assert rd.zero_mad and np.all(rd.z == 0)
    assert all(r["T_cur"] == 1.0 for r in eng("M3").observe(1, IDS6[:5], same))
    D = np.vstack([same[:4], same[0] + 0.5])            # exact consensus of 4 plus one departing client
    recs = eng("M3").observe(1, IDS6[:5], D)
    assert [r["T_cur"] for r in recs[:4]] == [1.0] * 4 and recs[4]["T_cur"] < 1e-6 and recs[4]["excluded"]


def test_trust_decreases_as_normalised_deviation_increases():
    recs = eng("M3", th=None).observe(1, [f"c{i}" for i in range(10)], deltas(5, k=10, outlier=3, scale=2.0))
    pairs = sorted((r["z"], r["T_cur"]) for r in recs)
    assert all(t1 >= t2 for (_, t1), (_, t2) in zip(pairs, pairs[1:]))
    assert all(r["T_cur"] == pytest.approx(1 / (1 + max(0.0, r["z"]))) for r in recs)


def test_m3_t_min_exclusion():
    recs = eng("M3").observe(1, IDS6, deltas(2, outlier=4))
    for r in recs:
        assert r["excluded"] == (r["T_cur"] < TH.T_min)
        assert r["exclusion_reason"] == ("T_cur_below_T_min" if r["excluded"] else None)
    assert recs[4]["excluded"]


def test_m3_has_no_memory():
    e = eng("M3")
    for r in range(1, 4):
        e.observe(r, IDS6, deltas(10 + r, outlier=r))
    D = deltas(99)
    after, fresh = e.observe(4, IDS6, D), eng("M3").observe(1, IDS6, D)
    for a, f in zip(after, fresh):
        assert {k: a[k] for k in ("deviation", "z", "T_cur", "excluded")} == {k: f[k] for k in ("deviation", "z", "T_cur", "excluded")}
        assert a["T_mem"] is None and a["trust_variance"] is None


# ------------------------------------------------------------------------------------------- M4
def test_m4_alpha_initialisation_and_recursion():
    assert cfg_for().trust.alpha == 0.7
    e = eng("M4", th=None)
    seq = [e.observe(r, IDS6, deltas(20 + r, outlier=1 if r == 2 else None)) for r in range(1, 5)]
    first = seq[0][1]
    assert first["T_mem"] == first["T_cur"] and first["previous_T_mem"] is None and first["alpha"] == 0.7
    for r in range(1, 4):
        prev, cur = seq[r - 1][1], seq[r][1]
        assert cur["previous_T_mem"] == prev["T_mem"]
        assert cur["T_mem"] == pytest.approx(0.7 * prev["T_mem"] + 0.3 * cur["T_cur"], abs=1e-15)


def test_m4_is_deterministic():
    runs = []
    for _ in range(2):
        e = eng("M4")
        runs.append([e.observe(r, IDS6, deltas(r, outlier=r % 6)) for r in range(1, 6)])
    assert json.dumps(runs) == json.dumps(runs)  # noqa: PLR0124
    assert runs[0] == runs[1]


def test_m4_excludes_on_memory_not_on_a_single_bad_round():
    e3, e4 = eng("M3"), eng("M4")
    for r in (1, 2, 3):
        e3.observe(r, IDS6, deltas(r)); e4.observe(r, IDS6, deltas(r))
    D = deltas(4, outlier=0, scale=3.0)
    r3, r4 = e3.observe(4, IDS6, D)[0], e4.observe(4, IDS6, D)[0]
    assert r3["excluded"] and r3["T_cur"] < TH.T_min
    assert r4["T_mem"] >= TH.T_min and not r4["excluded"]          # history keeps it above T_min
    assert r4["T_mem"] == pytest.approx(0.7 * r4["previous_T_mem"] + 0.3 * r4["T_cur"])


# ------------------------------------------------------------------------------------------- M5
def test_m5_variance_over_completed_history_and_stability():
    e = eng("M5", th=None)
    hist = {}
    for r in range(1, 7):
        for rec in e.observe(r, IDS6, deltas(30 + r, outlier=2 if r % 2 else None)):
            hist.setdefault(rec["client_id"], []).append(rec["T_cur"])
            assert rec["trust_variance"] == pytest.approx(np.var(hist[rec["client_id"]]), abs=1e-15)
            assert rec["stability"] == pytest.approx(1 - 4 * rec["trust_variance"])
    assert e._state["c02"].T_cur_hist == hist["c02"] and len(hist["c02"]) == 6


def test_m5_zero_variance_and_float_edges():
    assert population_variance([0.7] * 10) == 0.0 and stability_of(0.0) == 1.0
    assert population_variance([1 / 3] * 7) >= 0.0
    assert stability_of(0.25) == 0.0 and stability_of(0.2500000001) == 0.0 and stability_of(-1e-18) == 1.0
    assert population_variance([0.42]) == 0.0                     # first round: variance of one value
    same = np.tile(np.arange(5.0), (6, 1))
    e = eng("M5")
    for r in range(1, 5):
        recs = e.observe(r, IDS6, same)
    assert all(x["trust_variance"] == 0.0 and x["stability"] == 1.0 and not x["excluded"] for x in recs)


def test_m5_variance_exclusion_after_r_min():
    e = eng("M5", th=Thresholds(T_min=0.0, T_susp=0.0, tau_var=0.1, tau_var_susp=0.05))
    for r in range(1, 6):
        D = deltas(40 + r, outlier=1 if r % 2 else None, scale=3.0)   # c01 oscillates high/low trust
        recs = {x["client_id"]: x for x in e.observe(r, IDS6, D)}
        c = recs["c01"]
        if r < 3:
            assert not c["variance_excluded"]                        # fewer than r_min completed rounds
        if r >= 3:
            assert c["trust_variance"] > 0.1 and c["variance_excluded"] and "variance_above_tau_var" in c["exclusion_reason"]
    assert all(not recs[c]["variance_excluded"] for c in IDS6 if c != "c01")   # steady clients stay in


def test_m5_window_is_sensitivity_only():
    assert cfg_for().trust.variance_window == "all"
    a, w = eng("M5", th=None), eng("M5", th=None, window=2)
    for r in range(1, 6):
        D = deltas(50 + r, outlier=0 if r == 1 else None, scale=3.0)
        ra, rw = a.observe(r, IDS6, D)[0], w.observe(r, IDS6, D)[0]
    hist = a._state["c00"].T_cur_hist
    assert ra["trust_variance"] == pytest.approx(np.var(hist))
    assert rw["trust_variance"] == pytest.approx(np.var(hist[-2:]))
    assert ra["trust_variance"] != rw["trust_variance"]


# ------------------------------------------------------------------------------------------- reliability
def test_reliability_accounting_and_smoothing():
    e = eng("M3", th=Thresholds(T_min=0.05, T_susp=0.1))
    seq = []
    for r, out in enumerate([None, 0, None, 0, 0, None], start=1):
        seq.append(e.observe(r, IDS6, deltas(60 + r, outlier=out, scale=5.0))[0])
    exc = [s["excluded"] for s in seq]
    assert exc == [False, True, False, True, True, False]
    a = n = 0
    for s in seq:
        assert s["eligible_rounds"] == n and s["non_excluded_rounds"] == a
        assert s["reliability"] == pytest.approx((a + 1) / (n + 2))
        n += 1; a += 0 if s["excluded"] else 1
    assert seq[0]["reliability"] == 0.5


def test_trust_api_takes_only_ids_and_updates():
    # P5: one optional extra input, the server's own reference update (approved majority mode); default None.
    for fn in (TrustEngine.observe, TrustObserver.on_round):
        sig = inspect.signature(fn)
        assert list(sig.parameters) == ["self", "r", "client_ids", "deltas", "reference"]
        assert sig.parameters["reference"].default is None


FORBIDDEN = ("attacks", "ground_truth", "plan", "eval", "gnn", "coordination", "ledger", "data.split", "eval_sets")


def test_trust_package_imports_nothing_label_bearing():
    for f in (ROOT / "src/fdia/trust").glob("*.py"):
        tree = ast.parse(f.read_text())
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        bad = [m for m in mods if any(x in m for x in FORBIDDEN)]
        assert not bad, (f.name, bad)
        text = f.read_text()
        assert "is_malicious" not in text and "ground_truth" not in text and "active_rounds" not in text


def test_trust_depends_on_values_not_identities():
    D = deltas(70, outlier=2)
    perm = [3, 0, 5, 1, 2, 4]
    a = {r["client_id"]: r for r in eng("M5").observe(1, IDS6, D)}
    renamed = [f"x{i}" for i in range(6)]
    b = eng("M5").observe(1, renamed, D[perm])
    for j, rec in enumerate(b):
        orig = a[IDS6[perm[j]]]
        assert rec["T_cur"] == orig["T_cur"] and rec["deviation"] == orig["deviation"]


# ------------------------------------------------------------------------------------------- calibration
@pytest.fixture(scope="module")
def calib(prepared, tmp_path_factory):
    """Small honest-only calibrations (2 seeds x 4 rounds) for each tested (K, partition)."""
    out = tmp_path_factory.mktemp("cal")
    files = {}
    for k, mode in [(5, "iid"), (10, "iid"), (10, "non_iid"), (20, "iid")]:
        cfg = cfg_for("clean", **{"fl.num_clients": k, "partition.mode": mode, "run.output_dir": str(out),
                                  "calibration.seeds": [200, 201], "calibration.rounds": 4})
        path, doc = run_calibration(cfg, ROOT, prepared, "t")
        files[(k, mode)] = (path, doc)
    return files


def test_calibration_is_honest_only_deterministic_and_documented(prepared, calib, tmp_path):
    path, doc = calib[(10, "iid")]
    assert doc["uses_attacker_labels"] is False and doc["uses_test_data"] is False and doc["attack_type"] == "none"
    for m in ("M3", "M4", "M5"):
        sel, dist = doc["methods"][m]["selected"], doc["methods"][m]["distribution"]
        assert sel["T_min"] <= sel["T_susp"] and dist["min"] <= sel["T_min"] <= dist["max"]
        assert set(dist["candidates"]) == {f"{q:g}" for q in doc["candidate_quantiles"]}
    assert "tau_var" in doc["methods"]["M5"]["selected"]
    cfg = cfg_for("clean", **{"run.output_dir": str(tmp_path), "calibration.seeds": [200, 201], "calibration.rounds": 4})
    p2, _ = run_calibration(cfg, ROOT, prepared, "t")
    assert p2.read_bytes() == path.read_bytes()
    with pytest.raises(Exception, match="honest-only|calibration"):
        run_calibration(cfg_for("A_single", **{"calibration.seeds": [200], "calibration.rounds": 2}), ROOT, prepared, "x")


def test_calibration_quantiles_match_recorded_honest_signal(prepared):
    cfg = cfg_for("clean", **{"calibration.seeds": [200], "calibration.rounds": 4})
    obs = TrustObserver("x", cfg.trust.model_copy(update={"methods": ["M3"]}), None)
    c2 = cfg.model_copy(deep=True)
    c2.seeds.run_seed, c2.run.role, c2.fl.rounds = 200, "calibration", 4
    ExperimentRunner(type(cfg).model_validate(c2.model_dump()), ROOT, prepared, observers=[obs], phase="calibration").run(write=False)
    vals = obs.histories["M3"].values("T_cur", 3)
    from fdia.trust.calibration import _summary
    s = _summary(vals, [0.01])
    assert s["candidates"]["0.01"] == float(np.quantile(vals, 0.01)) and s["n"] == 2 * 10


def test_calibration_signature_must_match(prepared, calib):
    path, _ = calib[(10, "iid")]
    with pytest.raises(ValueError, match="was made for"):
        load_thresholds(path, cfg_for("clean", **{"fl.num_clients": 20}))
    with pytest.raises(ValueError, match="was made for"):
        load_thresholds(path, cfg_for("clean", **{"trust.alpha": 0.5}))


def test_calibration_runs_never_score_the_test_set(prepared):
    cfg = cfg_for("clean", **{"run.role": "calibration", "seeds.run_seed": 200, "fl.rounds": 2})
    r = ExperimentRunner(cfg, ROOT, prepared, phase="calibration")
    res = r.run(write=False)
    assert not r.uses_test_set and "test" not in res.metrics
    assert all(h["test"] is None for h in res.round_history)


# ------------------------------------------------------------------------------------------- integration
def _trust_cfg(calib, k, mode, scenario, out, rounds=4, **ov):
    path, _ = calib[(k, mode)]
    return cfg_for(scenario, **{"fl.num_clients": k, "partition.mode": mode, "fl.rounds": rounds,
                                "trust.calibration_file": str(path), "run.output_dir": str(out), **ov})


@pytest.mark.parametrize("k,mode", [(5, "iid"), (10, "iid"), (10, "non_iid"), (20, "iid")])
@pytest.mark.parametrize("scenario", ["clean", "A_single", "C_coordinated"])
def test_trust_runs_log_every_client_and_leave_fedavg_unchanged(prepared, calib, tmp_path, k, mode, scenario):
    cfg = _trust_cfg(calib, k, mode, scenario, tmp_path)
    runner, res = run_trust(cfg, ROOT, prepared, write=True)
    plain = ExperimentRunner(cfg, ROOT, prepared).run(write=False)               # no trust at all
    assert state_sha256(res.final_state) == state_sha256(plain.final_state)    # trust never alters the model
    for m in ("M2", "M3", "M4", "M5"):
        doc = json.loads((runner.run_dir / f"trust/{m}.json").read_text())
        assert [e["round"] for e in doc["rounds"]] == [1, 2, 3, 4]
        assert all(len(e["clients"]) == k and e["method"] == m for e in doc["rounds"])
        if m != "M2":
            assert doc["thresholds"]["T_min"] is not None
    ev = json.loads((runner.run_dir / "trust_eval.json").read_text())
    assert set(ev["methods"]) == {"M2", "M3", "M4", "M5"}
    meta = json.loads((runner.run_dir / "meta.json").read_text())
    assert meta["components"]["aggregation"] == "fedavg" and meta["components"]["gnn"] is False
    assert meta["components"]["coordination"] is False and meta["components"]["blockchain"] is False


@pytest.mark.parametrize("scenario", ["B_independent", "D_on_off", "E_stealthy", "F_majority"])
def test_remaining_attack_scenarios_run_with_trust(prepared, calib, tmp_path, scenario):
    runner, res = run_trust(_trust_cfg(calib, 10, "iid", scenario, tmp_path, rounds=3), ROOT, prepared)
    assert len(res.round_history) == 3 and (runner.run_dir / "trust/M5.json").exists()


def test_logged_trust_recomputes_from_persisted_updates_alone(prepared, calib, tmp_path):
    cfg = _trust_cfg(calib, 10, "iid", "D_on_off", tmp_path, rounds=5)
    runner, _ = run_trust(cfg, ROOT, prepared)
    hist = json.loads((runner.run_dir / "round_history.json").read_text())
    obs = TrustObserver(runner.run_id, cfg.trust, load_thresholds(ROOT / cfg.trust.calibration_file, cfg))
    for rd in hist["rounds"]:
        ids = [c["client_id"] for c in rd["clients"]]
        D = np.stack([torch.load(runner.run_dir / c["update_file"])["delta"].numpy().astype(np.float64)
                      for c in rd["clients"]])
        obs.on_round(rd["round"], ids, D)
    for m in cfg.trust.methods:
        logged = json.loads((runner.run_dir / f"trust/{m}.json").read_text())["rounds"]
        assert json.loads(json.dumps(obs.histories[m].rounds)) == logged


# ------------------------------------------------------------------------------------------- reproducibility
def test_trust_outputs_are_byte_identical_on_rerun(prepared, calib, tmp_path):
    digests = []
    for _ in range(2):
        cfg = _trust_cfg(calib, 10, "non_iid", "C_coordinated", tmp_path / "out", rounds=4)
        runner, _ = run_trust(cfg, ROOT, prepared)
        digests.append({p.relative_to(runner.run_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(runner.run_dir.rglob("*")) if p.is_file()
                        and p.name not in ("meta.json", "timings.json")})
        shutil.rmtree(tmp_path / "out")
    assert digests[0] == digests[1] and any(k.startswith("trust/") for k in digests[0])
