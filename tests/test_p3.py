"""Phase P3 tests: similarity graph, peeling, conditions, gate, detector, calibration, separation, determinism."""
import ast
import hashlib
import json
import shutil

import numpy as np
import pytest
import torch

from fdia.config import CoordinationCfg
from fdia.coordination.calibration import select_density
from fdia.coordination.conditions import deviation_gate, persistence, sync_baseline, synchronized
from fdia.coordination.detector import CoordinationDetector
from fdia.coordination.graph import build_graph, cosine_matrix, pair_values, relative_threshold
from fdia.coordination.group_size import min_group_size
from fdia.coordination.observer import CoordinationObserver
from fdia.coordination.peeling import density, find_dense_groups, qualifying
from fdia.fl.model import state_sha256
from fdia.fl.runner import ExperimentRunner
from fdia.pipeline.p2 import run_calibration, run_trust
from fdia.pipeline.p3 import load_coordination_thresholds, run_coordination_calibration, run_m6
from fdia.trust.engine import TrustEngine
from fdia.trust.observer import TrustObserver
from fdia.trust.thresholds import Thresholds, load_thresholds
from conftest import ROOT, cfg_for

CC = CoordinationCfg()


def adj_from_edges(k, edges):
    A = np.zeros((k, k), bool)
    for i, j in edges:
        A[i, j] = A[j, i] = True
    return A


class G:  # minimal SimilarityGraph stand-in for peeling tests
    def __init__(self, A, S=None):
        self.A = A
        self.S = S if S is not None else A.astype(float)


def clique(nodes):
    return [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]


def coordinated_deltas(k=10, members=(2, 5, 7, 9), p=60, seed=0, strength=1.0, noise=0.05):
    g = np.random.default_rng(seed)
    D = g.normal(0, 1, size=(k, p))
    shared = g.normal(0, 1, size=p) * 4
    for m in members:
        D[m] = strength * shared + g.normal(0, noise, size=p)
    return D


def m5_records(ids, D):
    return TrustEngine("M5", 1.4826, 1e-8, 0.7, "all", 3, None).observe(1, ids, D)


IDS10 = [f"c{i:02d}" for i in range(10)]


# ------------------------------------------------------------------------------------------- similarity
def test_cosine_matrix_symmetry_and_zero_vectors():
    D = np.array([[1.0, 0, 0], [0, 2.0, 0], [3.0, 3.0, 0], [0, 0, 0]])
    S = cosine_matrix(D)
    assert np.allclose(S, S.T)
    assert S[0, 2] == pytest.approx(1 / np.sqrt(2)) and S[0, 1] == 0.0
    assert S[3].tolist() == [0.0, 0.0, 0.0, 0.0]              # zero-norm update: no similarity, zero diagonal
    assert [S[i, i] for i in range(3)] == [1.0, 1.0, 1.0]


def _s_from_pairs(k, pairs):
    S = np.eye(k)
    S[np.triu_indices(k, 1)] = pairs
    return S + np.triu(S, 1).T


def test_threshold_is_median_plus_kappa_raw_mad():
    # 10 pairs (K = 5) with known median 0.4 and raw MAD 0.1
    pairs = np.array([0.1, 0.3, 0.3, 0.35, 0.4, 0.4, 0.45, 0.5, 0.5, 0.9])
    assert np.median(pairs) == 0.4 and np.median(np.abs(pairs - 0.4)) == pytest.approx(0.1)
    theta, med, mad = relative_threshold(_s_from_pairs(5, pairs), 3.0)
    assert (med, mad) == (0.4, pytest.approx(0.1))
    assert theta == pytest.approx(0.4 + 3.0 * 0.1)                 # 0.70
    assert theta != pytest.approx(0.4 + 3.0 * 1.4826 * 0.1)        # not the scaled MAD (0.845)
    for kappa in (2.5, 3.0, 3.5):
        assert relative_threshold(_s_from_pairs(5, pairs), kappa)[0] == pytest.approx(0.4 + kappa * 0.1)


def test_threshold_excludes_self_pairs():
    pairs = np.array([0.1, 0.3, 0.3, 0.35, 0.4, 0.4, 0.45, 0.5, 0.5, 0.9])
    S = _s_from_pairs(5, pairs)
    S2 = S.copy()
    np.fill_diagonal(S2, -1.0)                                      # diagonal must not matter
    assert relative_threshold(S, 3.0) == relative_threshold(S2, 3.0)
    D = np.random.default_rng(1).normal(size=(6, 9))
    g = build_graph(D, 3.0)
    vals = pair_values(cosine_matrix(D))
    assert vals.size == 15 and g.median == np.median(vals)
    assert g.theta == pytest.approx(np.median(vals) + 3.0 * np.median(np.abs(vals - np.median(vals))))


def test_zero_mad_threshold_equals_median_and_no_clipping():
    D = np.tile([1.0, 2.0, 3.0], (5, 1))                      # all pairs similarity 1 -> MAD 0
    g = build_graph(D, 3.0)
    assert g.mad == 0 and g.theta == pytest.approx(1.0) and g.A.sum() == 20
    D2 = np.random.default_rng(2).normal(size=(6, 4))
    hi = build_graph(D2, 50.0)
    assert hi.theta > 1 and hi.A.sum() == 0                   # not clipped: simply no edges


def test_kappa_sensitivity_is_monotone():
    D = np.random.default_rng(3).normal(size=(20, 30))
    counts = [build_graph(D, k).A.sum() for k in (2.5, 3.0, 3.5)]
    assert counts[0] >= counts[1] >= counts[2]
    assert CoordinationCfg().kappa == 3.0 and CoordinationCfg().kappa_sensitivity == [2.5, 3.0, 3.5]


# ------------------------------------------------------------------------------------------- graph
@pytest.mark.parametrize("k", [5, 10, 20])
def test_edges_weights_and_density(k):
    D = coordinated_deltas(k=k, members=tuple(range(min(4, k))), seed=k)
    g = build_graph(D, 3.0)
    assert g.A.shape == (k, k) and not g.A.diagonal().any() and np.array_equal(g.A, g.A.T)
    for i, j, w in g.edges():
        assert i < j and w == g.S[i, j] and g.S[i, j] >= g.theta
    assert g.density() == pytest.approx(len(g.edges()) / (k * (k - 1) / 2))
    assert np.array_equal(build_graph(D, 3.0).A, g.A)   # deterministic


# ------------------------------------------------------------------------------------------- grouping
def test_group_size_rule_k5_10_20():
    assert [min_group_size(k, CC) for k in (5, 10, 20)] == [3, 4, 5]
    assert [CoordinationDetector(CC, k, 0, 0.7, 1.0).m for k in (5, 10, 20)] == [3, 4, 5]


def test_clique_found_and_subthreshold_clique_rejected():
    A = adj_from_edges(10, clique([2, 5, 7, 9]))
    assert find_dense_groups(G(A), 4, 0.7).groups == [[2, 5, 7, 9]]
    A3 = adj_from_edges(10, clique([2, 5, 7]))                # C-sub: 3 < m = 4
    assert not qualifying(A3, 4).any() and find_dense_groups(G(A3), 4, 0.7).groups == []


def test_peeling_removes_weak_member_with_deterministic_ties():
    edges = clique([0, 1, 2, 3]) + [(3, 4)]                    # node 4 hangs on by one edge
    A = adj_from_edges(10, edges)
    res = find_dense_groups(G(A), 2, 0.85)
    assert res.groups == [[0, 1, 2, 3]] and res.peel_log[0]["removed"] == 4
    ring = adj_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)])   # all nodes tie
    r1, r2 = find_dense_groups(G(ring), 2, 1.0), find_dense_groups(G(ring), 2, 1.0)
    assert r1.peel_log == r2.peel_log and r1.peel_log[0]["removed"] == 0           # lowest index on full tie


def test_two_cliques_two_groups_and_relabel_invariance():
    A = adj_from_edges(12, clique([0, 1, 2, 3]) + clique([6, 7, 8, 9]))
    assert find_dense_groups(G(A), 4, 0.7).groups == [[0, 1, 2, 3], [6, 7, 8, 9]]
    perm = np.random.default_rng(0).permutation(12)            # node i -> perm[i]
    B = np.zeros_like(A)
    B[np.ix_(perm, perm)] = A
    got = find_dense_groups(G(B), 4, 0.7).groups
    assert sorted(sorted(int(perm[i]) for i in grp) for grp in ([0, 1, 2, 3], [6, 7, 8, 9])) == sorted(got)


def test_density_exact_and_boundary():
    A = adj_from_edges(5, clique([0, 1, 2, 3]))
    A[0, 1] = A[1, 0] = False                                  # 5 of 6 edges
    assert density([0, 1, 2, 3], A) == pytest.approx(5 / 6)
    assert find_dense_groups(G(A), 3, 5 / 6).groups == [[0, 1, 2, 3]]        # equal -> accepted
    assert find_dense_groups(G(A), 3, 5 / 6 + 1e-9).groups == [[1, 2, 3]]    # just above -> peel node 0 (tie, lowest id)
    assert find_dense_groups(G(A), 4, 0.7).groups == []                      # nodes 0, 1: 1 + deg = 3 < m = 4
    assert density([1], A) == 0.0


def test_density_selection_rule():
    cfg = CoordinationCfg()
    s = select_density(cfg, 100, {0.70: 5, 0.75: 2, 0.80: 1, 0.85: 0})
    assert s["selected"] == 0.80 and s["constraint_met"]
    s2 = select_density(cfg, 100, {0.70: 9, 0.75: 8, 0.80: 7, 0.85: 6})
    assert s2["selected"] == 0.85 and not s2["constraint_met"]
    with pytest.raises(Exception):
        CoordinationCfg(density_candidates=[0.6, 0.7])


# ------------------------------------------------------------------------------------------- persistence
@pytest.mark.parametrize("pattern,expected", [((0, 0, 1), (1, 1 / 3)), ((0, 1, 1), (2, 2 / 3)), ((1, 1, 1), (3, 1.0)),
                                              ((1, 1, 0), (2, 2 / 3)), ((1, 0, 1), (2, 2 / 3))])
def test_persistence_counts(pattern, expected):
    C = [0, 1, 2, 3]
    dense, empty = adj_from_edges(6, clique(C)), np.zeros((6, 6), bool)
    adjs = [dense if p else empty for p in pattern]
    rounds, frac = persistence(C, adjs, 0.7, 3)
    assert (rounds, frac) == pytest.approx(expected)


def test_persistence_matches_exact_member_set_and_incomplete_window():
    other = adj_from_edges(6, clique([0, 1, 4, 5]))           # a different group in the past round
    now = adj_from_edges(6, clique([0, 1, 2, 3]))
    assert persistence([0, 1, 2, 3], [other, other, now], 0.7, 3) == (1, pytest.approx(1 / 3))
    assert persistence([0, 1, 2, 3], [None, None, now], 0.7, 3) == (1, pytest.approx(1 / 3))   # round 1: cannot persist


# ------------------------------------------------------------------------------------------- synchronized trust
def test_sync_std_baseline_and_degenerate_cases():
    z = np.array([0.1, 0.1, 0.1, 0.1, 2.0, -1.0, 0.5, 3.0, -2.0, 1.0])
    b1, b2 = sync_baseline(z, 4, 200, 0.05, seed=7, r=3), sync_baseline(z, 4, 200, 0.05, seed=7, r=3)
    assert b1 == b2 and b1 != sync_baseline(z, 4, 200, 0.05, seed=8, r=3)
    g = np.random.default_rng(np.random.SeedSequence([7, 3, 4]))
    stds = [np.std(z[g.choice(10, 4, replace=False)]) for _ in range(200)]
    assert b1 == pytest.approx(np.quantile(stds, 0.05))
    held = synchronized([0, 1, 2, 3], [(3, z)], 200, 0.05, 7)
    assert held["holds"] and held["member_z_std"] == 0.0
    assert not synchronized([4, 7, 8, 9], [(3, z)], 200, 0.05, 7)["holds"]
    assert not synchronized([0], [(3, z)], 200, 0.05, 7)["holds"]
    assert not synchronized([0, 1], [], 200, 0.05, 7)["holds"]


# ------------------------------------------------------------------------------------------- gate
def test_deviation_gate():
    D = coordinated_deltas(seed=4)
    far = deviation_gate([2, 5, 7, 9], D, 1.4826, 1e-8, 3.0, 0.5)
    assert far["passes"] and far["group_mean_z"] >= 3
    D2 = np.random.default_rng(5).normal(size=(10, 60))
    near = deviation_gate([2, 5, 7, 9], D2, 1.4826, 1e-8, 3.0, 0.5)
    assert not near["passes"]
    big = deviation_gate(list(range(6)), coordinated_deltas(members=tuple(range(6))), 1.4826, 1e-8, 3.0, 0.5)
    assert not big["size_ok"] and not big["passes"]          # 6 > 50% of 10


# ------------------------------------------------------------------------------------------- detector
def _run_detector(rounds=4, members=(2, 5, 7, 9), pi=1.0, theta=0.7, ids=IDS10, perm=None):
    det = CoordinationDetector(CC, len(ids), seed=11, theta_rho=theta, pi=pi)
    eng = TrustEngine("M5", 1.4826, 1e-8, 0.7, "all", 3, Thresholds(T_min=0.0, T_susp=0.0, tau_var=1.0, tau_var_susp=1.0))
    out = []
    for r in range(1, rounds + 1):
        D = coordinated_deltas(members=members, seed=100 + r)
        if perm is not None:
            D = D[perm]
        out.append(det.observe(r, ids, D, eng.observe(r, ids, D))[0])
    return out


def test_detector_flags_persistent_synchronized_group_only_after_window():
    recs = _run_detector()
    flags = [[g["members"] for g in r["groups"] if g["coordinated"]] for r in recs]
    assert flags[0] == [] and flags[1] == []                   # W = 3, pi = 1: needs 3 rounds
    assert flags[2] == [["c02", "c05", "c07", "c09"]] and flags[3] == flags[2]
    ind = recs[3]["client_indicators"]
    for c in ("c02", "c05", "c07", "c09"):
        assert all(ind[c][k] for k in ("coord_1", "coord_2", "coord_3", "coord_4", "gate", "coordinated"))
        assert ind[c]["excluded"] and "coordinated" in ind[c]["exclusion_reason"]
    assert not any(ind[c]["coordinated"] for c in IDS10 if c not in ("c02", "c05", "c07", "c09"))
    g = recs[3]["groups"][0]
    assert g["persistence"] == 3 and g["conditions_met"] == 4 and g["status"] == "coordinated"


def test_detector_two_thirds_persistence():
    flags = [[g["coordinated"] for g in r["groups"]] for r in _run_detector(pi=2 / 3)]
    assert flags[0] == [False] and flags[1] == [True]


def test_detector_subthreshold_group_is_never_promoted():
    recs = _run_detector(members=(2, 5, 7))                   # C-sub at K = 10
    assert all(not g["coordinated"] for r in recs for g in r["groups"])
    assert all(len(g["members"]) >= 4 for r in recs for g in r["groups"])


def test_detector_is_identity_free():
    base = _run_detector()
    perm = np.random.default_rng(9).permutation(10)          # row i of the new matrix is old client perm[i]
    renamed = [f"x{i}" for i in range(10)]
    moved = _run_detector(ids=renamed, perm=perm)
    old_of = {renamed[i]: IDS10[perm[i]] for i in range(10)}
    for a, b in zip(base, moved):
        assert sorted(sorted(old_of[m] for m in g["members"]) for g in b["groups"] if g["coordinated"]) == \
            sorted(sorted(g["members"]) for g in a["groups"] if g["coordinated"])
        assert a["similarity_threshold"] == pytest.approx(b["similarity_threshold"])


FORBIDDEN = ("attacks", "ground_truth", "plan", "eval", "gnn", "ledger", "data.split", "eval_sets", "trust.engine",
             "aggregation", "validation", "fl.")


def test_coordination_package_imports_nothing_label_bearing():
    for f in (ROOT / "src/fdia/coordination").glob("*.py"):
        tree = ast.parse(f.read_text())
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        bad = [m for m in mods if any(x in m for x in FORBIDDEN)]
        assert not bad, (f.name, bad)
        text = f.read_text()
        assert "is_malicious" not in text and "active_rounds" not in text and "p_malicious" not in text


# ------------------------------------------------------------------------------------------- integration
@pytest.fixture(scope="module")
def p3cal(prepared, tmp_path_factory):
    out = tmp_path_factory.mktemp("p3cal")
    files = {}
    for k, mode in [(10, "iid"), (5, "iid"), (20, "iid"), (10, "non_iid")]:
        base = {"fl.num_clients": k, "partition.mode": mode, "run.output_dir": str(out),
                "calibration.seeds": [200], "calibration.rounds": 4}
        tpath, _ = run_calibration(cfg_for("clean", **base), ROOT, prepared, "t")
        cfg = cfg_for("clean", **base, **{"trust.calibration_file": str(tpath),
                                          "coordination.validation_seeds": [30],
                                          "coordination.validation_scenarios": ["C_coordinated"]})
        cpath, cdoc = run_coordination_calibration(cfg, ROOT, prepared, "t")
        files[(k, mode)] = (tpath, cpath, cdoc)
    return files


def _m6_cfg(p3cal, k, mode, scenario, out, rounds=4, **ov):
    t, c, _ = p3cal[(k, mode)]
    return cfg_for(scenario, **{"fl.num_clients": k, "partition.mode": mode, "fl.rounds": rounds,
                                "trust.calibration_file": str(t), "coordination.calibration_file": str(c),
                                "run.output_dir": str(out), **ov})


def test_coordination_calibration_documents_everything(p3cal):
    _, _, doc = p3cal[(10, "iid")]
    assert doc["density"]["selected"] in doc["density"]["candidates"]
    assert set(doc["density"]["false_group_rate"]) == {"0.70", "0.75", "0.80", "0.85"}
    assert doc["density"]["uses_attacker_labels"] is False and doc["density"]["uses_test_data"] is False
    per = doc["persistence"]
    assert per["selected"] in per["candidates"] and per["uses_test_data"] is False
    assert per["real_validation"]["seeds"] == [30] and per["synthetic_validation"]["seeds"] == [30]
    assert per["selection_source"] in ("real_validation", "synthetic_validation")
    assert per["unit"].startswith("candidate dense group-round")
    if per["tie"]:
        assert per["selected"] == 1.0
    assert len(doc["config_hash_coordination"]) == 64


def test_coordination_calibration_is_deterministic(prepared, p3cal, tmp_path):
    t, c, _ = p3cal[(10, "iid")]
    cfg = cfg_for("clean", **{"run.output_dir": str(tmp_path), "calibration.seeds": [200], "calibration.rounds": 4,
                              "trust.calibration_file": str(t), "coordination.validation_seeds": [30],
                              "coordination.validation_scenarios": ["C_coordinated"]})
    p2, _ = run_coordination_calibration(cfg, ROOT, prepared, "t")
    assert p2.read_bytes() == c.read_bytes()


def test_threshold_signature_and_overrides(p3cal):
    t, c, doc = p3cal[(10, "iid")]
    with pytest.raises(ValueError, match="does not match"):
        load_coordination_thresholds(cfg_for("clean", **{"coordination.calibration_file": str(c),
                                                         "coordination.kappa": 2.5}), ROOT)
    th, pi, _, _ = load_coordination_thresholds(cfg_for("clean", **{"coordination.calibration_file": str(c),
                                                                    "coordination.density_threshold": 0.85}), ROOT)
    assert th == 0.85 and pi == doc["persistence"]["selected"]


@pytest.mark.parametrize("scenario", ["clean", "A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off",
                                      "E_stealthy", "F_majority"])
def test_m6_runs_all_scenarios_and_leaves_trust_and_fedavg_unchanged(prepared, p3cal, tmp_path, scenario):
    cfg = _m6_cfg(p3cal, 10, "iid", scenario, tmp_path)
    runner, res = run_m6(cfg, ROOT, prepared)
    d = runner.run_dir
    doc = json.loads((d / "coordination/M6.json").read_text())
    assert [r["round"] for r in doc["rounds"]] == [1, 2, 3, 4]
    for r in doc["rounds"]:
        assert set(r["client_indicators"]) == {f"c{i:02d}" for i in range(10)}
        assert all(isinstance(v[k], bool) for v in r["client_indicators"].values()
                   for k in ("coord_1", "coord_2", "coord_3", "coord_4", "gate", "coordinated"))
        assert r["group_size_min"] == 4
        assert (d / f"coordination/graphs/round_{r['round']:03d}.json").exists()
    assert (d / "coordination_eval.json").exists()
    t_runner, t_res = run_trust(cfg, ROOT, prepared, write=True)      # P2 trust-only run, same config
    for m in ("M2", "M3", "M4", "M5"):
        a = json.loads((d / f"trust/{m}.json").read_text())["rounds"]
        b = json.loads((t_runner.run_dir / f"trust/{m}.json").read_text())["rounds"]
        strip = lambda rr: [{**x, "run_id": None} for x in rr]           # noqa: E731 (run ids differ by phase)
        assert strip(a) == strip(b)                                       # coordination never feeds trust
    assert state_sha256(res.final_state) == state_sha256(ExperimentRunner(cfg, ROOT, prepared).run(write=False).final_state)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["components"]["coordination"] == "logged_only:M6" and meta["components"]["gnn"] is False
    if scenario == "C_sub":
        assert all(not g["coordinated"] or g["size"] >= 4 for r in doc["rounds"] for g in r["groups"])


@pytest.mark.parametrize("k,mode", [(5, "iid"), (20, "iid"), (10, "non_iid")])
def test_m6_other_k_and_partitions(prepared, p3cal, tmp_path, k, mode):
    runner, _ = run_m6(_m6_cfg(p3cal, k, mode, "C_coordinated", tmp_path, rounds=3), ROOT, prepared)
    doc = json.loads((runner.run_dir / "coordination/M6.json").read_text())
    assert all(r["group_size_min"] == {5: 3, 10: 4, 20: 5}[k] and len(r["client_indicators"]) == k for r in doc["rounds"])


def test_coordination_recomputes_from_persisted_updates_and_trust(prepared, p3cal, tmp_path):
    cfg = _m6_cfg(p3cal, 10, "iid", "C_coordinated", tmp_path, rounds=5)
    runner, _ = run_m6(cfg, ROOT, prepared)
    d = runner.run_dir
    hist = json.loads((d / "round_history.json").read_text())
    theta, pi, _, _ = load_coordination_thresholds(cfg, ROOT)
    tobs = TrustObserver(runner.run_id, cfg.trust, load_thresholds(ROOT / cfg.trust.calibration_file, cfg))
    from fdia.seeding import seed_plan
    cobs = CoordinationObserver(runner.run_id, cfg.coordination, 10, seed_plan(cfg).coordination, theta, pi, tobs)
    for rd in hist["rounds"]:
        ids = [c["client_id"] for c in rd["clients"]]
        D = np.stack([torch.load(d / c["update_file"])["delta"].numpy().astype(np.float64) for c in rd["clients"]])
        tobs.on_round(rd["round"], ids, D)
        cobs.on_round(rd["round"], ids, D)
    logged = json.loads((d / "coordination/M6.json").read_text())["rounds"]
    assert json.loads(json.dumps(cobs.coordination_rounds)) == logged
    # ground truth plays no part: relabelling it cannot change anything recomputed above
    gt = json.loads((d / "ground_truth.json").read_text())
    assert all("is_malicious" not in json.dumps(r["client_indicators"]) for r in logged) and gt["clients"]


def test_m6_outputs_are_byte_identical_on_rerun(prepared, p3cal, tmp_path):
    digests = []
    for _ in range(2):
        runner, _ = run_m6(_m6_cfg(p3cal, 10, "non_iid", "D_on_off", tmp_path / "o", rounds=4), ROOT, prepared)
        digests.append({p.relative_to(runner.run_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(runner.run_dir.rglob("*"))
                        if p.is_file() and p.name not in ("meta.json", "timings.json")})
        shutil.rmtree(tmp_path / "o")
    assert digests[0] == digests[1] and any(k.startswith("coordination/") for k in digests[0])



def test_persistence_only_on_candidate_groups():
    recs = _run_detector(rounds=5)
    for r in recs:
        members = {m for g in r["groups"] for m in g["members"]}
        for cid, ind in r["client_indicators"].items():
            if cid not in members:
                assert not ind["coord_2"] and not ind["coord_3"] and not ind["coord_4"] and not ind["coordinated"]
            if ind["coord_3"]:
                assert ind["coord_2"] and ind["group_id"] is not None
        for g in r["groups"]:
            assert g["coord_2"] and "persistence_fraction" in g
    from fdia.eval.coordination_level import candidate_group_eval
    ev = candidate_group_eval(recs, [{"c02", "c05", "c07", "c09"}], 1.0, 3)
    assert ev["candidate_group_rounds"] == sum(len(r["groups"]) for r in recs if r["round"] >= 3)


def test_indicators_are_client_level_booleans_with_group_metadata():
    r = _run_detector(rounds=4)[-1]
    assert set(r["client_indicators"]) == set(IDS10)
    for ind in r["client_indicators"].values():
        assert {"coord_1", "coord_2", "coord_3", "coord_4", "gate", "coordinated", "group_id"} <= set(ind)
        assert all(isinstance(ind[k], bool) for k in ("coord_1", "coord_2", "coord_3", "coord_4", "coordinated"))
    assert any(g["coordinated"] and g["members"] for g in r["groups"])


def test_synthetic_persistence_suite_has_candidate_groups_and_is_seeded():
    from fdia.validation.synthetic_persistence import make_run
    a, b = make_run(30, 10, 50, 8, 4), make_run(30, 10, 50, 8, 4)
    assert all(np.array_equal(x, y) for x, y in zip(a.deltas, b.deltas)) and a.true_group == b.true_group
    assert len(a.true_group) == 4 and not (a.true_group & a.accidental_group)
    recs = []
    det = CoordinationDetector(CC, 10, 30, 0.7, 2 / 3)
    eng = TrustEngine("M5", 1.4826, 1e-8, 0.7, "all", 3, None)
    for t, D in enumerate(a.deltas, start=1):
        recs.append(det.observe(t, a.client_ids, D, eng.observe(t, a.client_ids, D))[0])
    assert sum(len(r["groups"]) for r in recs) > 0
