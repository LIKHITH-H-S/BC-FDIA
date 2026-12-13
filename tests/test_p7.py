"""Phase P7 tests: the read-only API serves exactly the stored P5/P6 values, the dashboards are data-driven,
ground truth is never a detector input, the ledger verdict is the P6 verifier's, and what-if writes nothing."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fdia.api.app import EXPORTS, MISSING, create_app
from fdia.api.store import Store
from fdia.api.whatif import WHATIF_LABEL
from fdia.ledger.block import LedgerCfg
from fdia.ledger.chain import verify_chain
from conftest import ROOT

DASH = ROOT / "dashboard"
RUN = ("main", "M8_C_coordinated_K10_iid_s100_144d10fe")
pytestmark = pytest.mark.skipif(not (ROOT / "results/p5/index/main.jsonl").exists(),
                                reason="needs the stored P5 matrix")


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ROOT))


@pytest.fixture(scope="module")
def store():
    return Store(ROOT)


def ok(client, url, **params):
    r = client.get(url, params=params or None)
    assert r.status_code == 200, (url, r.status_code, r.text[:300])
    return r.json()


def run_url(suffix=""):
    return f"/api/runs/{RUN[0]}/{RUN[1]}{suffix}"


def tree_digest(paths):
    """Digest of the stored artifacts, to prove nothing was written."""
    h = hashlib.sha256()
    for p in sorted(paths):
        for f in sorted(Path(p).rglob("*")) if Path(p).is_dir() else [Path(p)]:
            if f.is_file():
                h.update(str(f.relative_to(ROOT)).encode())
                h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


# ------------------------------------------------------------------------------- data integrity vs stored P5
def test_api_run_values_equal_the_stored_p5_files(client, store):
    meta = store.run_file(*RUN, "meta")
    rounds = store.run_file(*RUN, "rounds")["rounds"]
    metrics = store.run_file(*RUN, "metrics")
    d = ok(client, run_url())
    c = d["context"]
    assert (c["run_id"], c["method"], c["scenario"], c["K"], c["partition"], c["seed"]) == \
           (meta["run_id"], meta["method"], meta["scenario"], meta["num_clients"], meta["partition"], meta["seed"])
    assert c["config_hash"] == meta["config_hash"] and c["rounds"] == len(rounds)
    assert c["canonical_client_order"] == meta["canonical_client_order"]
    assert d["metrics"] == metrics                                    # passed through unchanged
    # round records
    rr = ok(client, run_url("/rounds"))["rounds"]
    assert [x["round"] for x in rr] == [x["round"] for x in rounds]
    for a, b in zip(rr, rounds):
        assert (a["global_sha256_before"], a["global_sha256_after"], a["excluded"], a["eligible"]) == \
               (b["global_sha256_before"], b["global_sha256_after"], b["excluded"], b["eligible"])
    one = ok(client, run_url("/rounds/12"))
    assert one["round"] == next(x for x in rounds if x["round"] == 12)
    # per-client series
    stored12 = next(x for x in rounds if x["round"] == 12)
    tr = ok(client, run_url("/trust"))["series"]
    for cl in stored12["clients"]:
        row = next(x for x in tr[cl["client_id"]] if x["round"] == 12)
        for k in ("T_cur", "T_mem", "z", "trust_variance", "stability", "reliability"):
            assert row[k] == cl[k], (cl["client_id"], k)
    ag = ok(client, run_url("/aggregation"))["rounds"]
    for a, b in zip(ag, rounds):
        assert [x["weight"] for x in a["clients"]] == [x["weight"] for x in b["clients"]]
        assert [x["a_k"] for x in a["clients"]] == [x["a_k"] for x in b["clients"]]
        assert [x["n_effective"] for x in a["clients"]] == [x["n_effective"] for x in b["clients"]]
    g = ok(client, run_url("/gnn"))
    assert g["metrics"] == metrics["gnn"] and g["p_thr"] == meta["gnn"]["p_thr"]
    for cl in stored12["clients"]:
        assert next(x for x in g["series"][cl["client_id"]] if x["round"] == 12)["p_malicious"] == cl["p_malicious"]
    co = ok(client, run_url("/coordination"))
    assert co["metrics"] == metrics["coordination"]
    assert co["rounds"][11]["groups"] == stored12["coordination_groups"]
    hist = ok(client, run_url("/clients/c07"))["history"]
    assert [h["round"] for h in hist] == [x["round"] for x in rounds]
    assert hist[11]["weight"] == next(x for x in stored12["clients"] if x["client_id"] == "c07")["weight"]


def test_run_selection_filters_return_the_right_runs(client, store):
    total = len(store.index())
    assert ok(client, "/api/health")["p5_runs_indexed"] == total == 2570
    for f, v in (("method", "M5"), ("scenario", "D_on_off"), ("partition", "non_iid"), ("set", "scale"),
                 ("reference", "server"), ("setting", "kappa=2.5")):
        d = ok(client, "/api/runs", **{f: v, "limit": 500})
        assert d["total"] > 0
        assert all(r[f if f != "set" else "set"] == v for r in d["runs"]), f
        expected = sum(1 for r in store.index() if r[f] == v)
        assert d["total"] == expected, f
    d = ok(client, "/api/runs", method="M8", scenario="C_coordinated", partition="iid", seed=100, K=10, limit=50)
    ids = [r["run_id"] for r in d["runs"]]
    assert RUN[1] in ids
    row = next(r for r in d["runs"] if r["run_id"] == RUN[1])
    stored = store.run_row(*RUN)
    for k in ("method", "scenario", "K", "partition", "seed", "config_hash", "client_f1", "honest_fpr",
              "record_f1", "asr", "attacker_weight_share"):
        assert row[k] == stored[k], k
    facets = ok(client, "/api/runs/facets")
    assert facets["method"] == sorted({r["method"] for r in store.index()})
    assert facets["K"] == [5, 10, 20] and set(facets["partition"]) == {"iid", "non_iid"}


def test_run_index_is_paginated_and_does_not_ship_the_whole_matrix(client):
    d = ok(client, "/api/runs")
    assert d["limit"] == 50 and len(d["runs"]) == 50 and d["total"] == 2570
    page2 = ok(client, "/api/runs", offset=50, limit=50)
    assert {r["run_id"] for r in d["runs"]} & {r["run_id"] for r in page2["runs"]} == set()
    assert client.get("/api/runs", params={"limit": 5000}).status_code == 422     # cap enforced
    assert len(ok(client, "/api/runs", limit=500)["runs"]) == 500


# ------------------------------------------------------------------------------- ground truth
DETECTOR_ENDPOINTS = ["/rounds", "/rounds/12", "/trust", "/coordination", "/gnn", "/aggregation", "/clients",
                      "/clients/c07", "/ledger"]


def keys_of(obj, out=None):
    """Every mapping key appearing anywhere in a response."""
    out = set() if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            keys_of(v, out)
    elif isinstance(obj, list):
        for v in obj:
            keys_of(v, out)
    return out


LABEL_KEYS = {"is_malicious", "attack_type", "base_primitive", "poison_assembly", "label_concealment",
              "injected_count", "active_rounds_list", "attackers", "true_groups", "num_attackers"}


def test_ground_truth_is_never_part_of_a_detector_view(client):
    """No ground-truth field reaches a detector view. Evaluation metrics computed from labels AFTER the run are
    allowed, but only inside a named metrics object - never in the round records, the per-client series or the
    run context that every detector page carries."""
    for suffix in DETECTOR_ENDPOINTS:
        d = client.get(run_url(suffix)).json()
        leaked = LABEL_KEYS & keys_of({k: v for k, v in d.items() if k not in ("metrics", "summary")})
        assert not leaked, (suffix, leaked)
        assert LABEL_KEYS & keys_of(d.get("context", {})) == set(), suffix
        for part in ("round", "rounds", "series", "stages", "clients", "blocks", "block", "history"):
            assert LABEL_KEYS & keys_of(d.get(part, {})) == set(), (suffix, part)


def test_label_derived_metrics_are_confined_to_named_metrics_objects(client):
    """A run's own metrics are evaluation output and may split honest from malicious; they must sit under
    `metrics`/`summary`, which the dashboard renders as evaluation panels, not as detector state."""
    g = ok(client, run_url("/gnn"))
    assert "malicious" in keys_of(g["metrics"])            # label-split counts live in metrics
    assert {"honest", "malicious", "attacker_active"} & keys_of(g["series"]) == set()
    t = ok(client, run_url("/trust"))
    assert "attacker_active" in keys_of(t["summary"])
    assert {"honest", "attacker_active"} & keys_of(t["series"]) == set()
    # `status` is a detector output (Genuine / Suspicious / FDIA attacker), not a label
    statuses = {r["status"] for series in t["series"].values() for r in series}
    assert statuses <= {"genuine", "suspicious", "fdia_attacker"}


def test_ground_truth_endpoint_is_explicitly_labelled_evaluation_only(client, store):
    d = ok(client, run_url("/ground_truth"))
    gt = store.run_file(*RUN, "ground_truth")
    assert d["label"] == "Ground truth - evaluation only"
    assert "evaluation only" in d["visibility"]
    assert d["attackers"] == sorted(c["client_id"] for c in gt["clients"] if c["is_malicious"])
    assert d["clients"] == gt["clients"]
    note = ok(client, run_url("/rounds/12"))["ground_truth_note"]
    assert "evaluation only" in note and "not an input" in note


def test_detector_pages_do_not_require_ground_truth(client, store, tmp_path):
    """Every detector view still works when ground_truth.json is absent."""
    stripped = tmp_path / "results/p5/runs" / RUN[0] / RUN[1]
    stripped.mkdir(parents=True)
    for f in ("meta.json", "rounds.json", "metrics.json"):
        shutil.copy(store.run_dir(*RUN) / f, stripped / f)
    (tmp_path / "results/p5/index").mkdir(parents=True)
    rows = [json.loads(l) for l in (ROOT / "results/p5/index/main.jsonl").read_text().splitlines()]
    (tmp_path / "results/p5/index/main.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows if r["run_id"] == RUN[1]) + "\n")
    c2 = TestClient(create_app(tmp_path))
    for suffix in ["/rounds", "/rounds/12", "/trust", "/coordination", "/gnn", "/aggregation", "/clients"]:
        assert c2.get(run_url(suffix)).status_code == 200, suffix
    r = c2.get(run_url("/ground_truth"))
    assert r.status_code == 404 and "not available" in r.json()["detail"]


# ------------------------------------------------------------------------------- ledger
def test_ledger_values_and_verdict_come_from_p6(client, store):
    summ = store.ledger_file(*RUN, "summary")
    full = store.ledger_file(*RUN, "ledger")
    d = ok(client, run_url("/ledger"))
    assert d["chain_length"] == summ["chain_length"] == len(full["blocks"])
    assert d["difficulty"] == summ["difficulty"] == 3
    assert d["latest_block"] == summ["latest_block"]
    assert [b["block_hash"] for b in d["blocks"]] == [b["block_hash"] for b in full["blocks"]]
    assert [b["merkle_root"] for b in d["blocks"]] == [b["merkle_root"] for b in full["blocks"]]
    assert [b["nonce"] for b in d["blocks"]] == [b["nonce"] for b in full["blocks"]]
    one = ok(client, run_url("/ledger"), block=11)["block"]
    assert one["block_hash"] == full["blocks"][11]["block_hash"]
    assert one["records"] == full["blocks"][11]["records"]
    assert "delta" not in json.dumps(one)                      # digests only, never raw updates

    v = ok(client, run_url("/ledger/verification"))["verification"]
    assert v == store.ledger_file(*RUN, "verification")
    # the served verdict is what the P6 verifier produces when re-run now, not a frontend invention
    fresh = verify_chain(full)
    assert v["valid"] == fresh["valid"] and v["status"] == fresh["status"]
    assert [b["checks"] for b in v["blocks"]] == [b["checks"] for b in fresh["blocks"]]
    assert "fdia.ledger.chain.verify_chain" in ok(client, run_url("/ledger/verification"))["source"]


def test_tamper_demo_comes_from_p6_and_shows_the_named_failures(client, store):
    d = ok(client, run_url("/ledger/tamper"))
    assert d["tamper_demo"] == store.ledger_file(*RUN, "tamper_demo")
    t = d["tamper_demo"]
    assert t["original"]["verdict"] == "VALID"
    assert {k: v["status"] for k, v in t["variants"].items()} == {
        "naive_record_edit": ["invalid_merkle", "invalid_records_digest"],
        "digests_fixed_not_remined": ["invalid_block"],
        "rehashed_block": ["broken_chain"]}
    assert all(v["verdict"] == "INVALID" for v in t["variants"].values())
    assert "tamper-evident simulated hash-linked blockchain ledger" in d["wording"]
    idx = ok(client, "/api/ledgers")
    assert idx["ledgers"] == 12 and idx["all_valid"] and idx["all_tamper_demos_detected"]


def test_runs_without_a_ledger_say_so_instead_of_inventing_one(client, store):
    row = next(r for r in store.index() if not store.has_ledger(r["set"], r["run_id"]))
    d = ok(client, f"/api/runs/{row['set']}/{row['run_id']}")
    assert d["ledger"] is None and d["ledger_note"] == MISSING
    assert client.get(f"/api/runs/{row['set']}/{row['run_id']}/ledger").status_code == 404


# ------------------------------------------------------------------------------- evaluation
def test_evaluation_values_match_the_stored_analysis(client, store):
    stored = store.analysis_csv("method_summary")
    d = ok(client, "/api/evaluation/methods", cells="both")
    assert d["rows"] == stored
    for m in [f"M{i}" for i in range(1, 9)]:
        api = next(r for r in d["rows"] if r["method"] == m and r["cells"] == "attacked")
        csvrow = next(r for r in stored if r["method"] == m and r["cells"] == "attacked")
        for k in ("client_f1", "honest_fpr", "record_f1", "asr", "attacker_weight_share",
                  "attacker_detection_rate", "runs"):
            assert api[k] == csvrow[k], (m, k)
    summary = store.analysis_json("summary")
    s = ok(client, "/api/evaluation/summary")
    assert s["method_summary"] == summary["method_summary"]
    assert s["paired_overall"] == summary["paired_overall"]
    assert s["run_counts"] == summary["run_counts"]
    assert ok(client, "/api/evaluation/scenarios", set="main",
              default_fractions_only=False)["rows"] == store.analysis_csv("comparison_main")
    assert ok(client, "/api/evaluation/ablation")["rows"] == store.analysis_csv("comparison_loo")
    assert ok(client, "/api/evaluation/gnn") == store.analysis_json("gnn")
    assert ok(client, "/api/evaluation/paired")["pairs"] == store.analysis_json("paired")
    assert ok(client, "/api/evaluation/coordination")["rows"] == store.analysis_json("coordination")
    sc = ok(client, "/api/evaluation/scale")
    assert sc["K20"] == store.analysis_csv("comparison_scale")
    assert all(r["K"] == 5 for r in sc["K5"]) and "not retrained per K" in sc["gnn_training_note"]


def test_no_missing_metric_is_converted_to_zero(client):
    """M1 and M2 have no client-level detection metrics: they must stay null, not become 0."""
    rows = ok(client, "/api/evaluation/methods", cells="attacked")["rows"]
    for m in ("M1", "M2"):
        r = next(x for x in rows if x["method"] == m)
        assert r["client_f1"] is None and r["attacker_detection_rate"] is None, m
        assert r["record_f1"] is not None                       # these methods do have a global model
    for m in [f"M{i}" for i in range(3, 9)]:
        assert next(x for x in rows if x["method"] == m)["client_f1"] is not None, m
    clean = ok(client, "/api/evaluation/scenarios", set="main")["rows"]
    for r in clean:
        if r["scenario"] == "clean":
            assert r["asr"] is None                              # no attacker, so ASR is undefined
    g = ok(client, run_url("/gnn"))
    m1 = ok(client, "/api/runs/main/" + next(
        r["run_id"] for r in ok(client, "/api/runs", method="M1", scenario="C_coordinated", seed=100,
                                partition="iid", limit=5)["runs"]) + "/gnn")
    assert m1["applies"] is False and MISSING in m1["note"]


def test_exports_stream_the_stored_csv_unchanged(client):
    for name in EXPORTS:
        path = ROOT / "results/p5/analysis" / f"{name}.csv"
        r = client.get(f"/api/evaluation/export/{name}.csv")
        if not path.exists():
            assert r.status_code == 404
            continue
        assert r.status_code == 200 and r.content == path.read_bytes(), name
        assert "attachment" in r.headers["content-disposition"]
    assert client.get("/api/evaluation/export/secrets.csv").status_code == 404


def test_findings_are_built_from_the_stored_analysis(client, store):
    f = ok(client, "/api/evaluation/findings")["findings"]
    assert len(f) == 9 and all("claim" in x and "evidence" in x for x in f)
    pairs = store.analysis_json("summary")["paired_overall"]
    want = next(r for r in pairs if r["pair"] == "M5-M4" and r["metric"] == "client_f1")
    assert f[0]["evidence"]["paired_client_f1_difference"] == want["mean_diff"]
    assert f[0]["evidence"]["wilcoxon_p"] == want["wilcoxon_p"]
    coord = next(r for r in pairs if r["pair"] == "M6-M5" and r["metric"] == "client_f1")
    assert f[1]["evidence"]["identical_pairs"] == coord["ties"]
    assert f[1]["evidence"]["coordinated_groups_flagged_in_main_set"] == 0
    loo = store.analysis_json("summary")["loo_paired_overall"]
    gnn_loo = next(r for r in loo if r["pair"] == "M8-no_gnn-M8" and r["metric"] == "client_f1")
    assert f[5]["evidence"]["without_gnn_client_f1"] == gnn_loo["mean_diff"]
    assert f[5]["evidence"]["without_coordination_client_f1"] == 0.0


# ------------------------------------------------------------------------------- what-if
def test_whatif_is_labelled_recomputed_and_never_persisted(client):
    watched = [ROOT / "results/p5/runs" / RUN[0] / RUN[1], ROOT / "results/p5/analysis",
               ROOT / "results/p5/index", ROOT / "results/p6"]
    before = tree_digest(watched)
    stored = ok(client, run_url("/rounds/12"))["round"]
    body = {"set": RUN[0], "run_id": RUN[1], "round": 12, "p_malicious": {"c07": 0.0},
            "trust": {"c00": 0.01}, "force_excluded": ["c01"], "force_included": []}
    r = client.post("/api/whatif", json=body)
    assert r.status_code == 200
    d = r.json()
    assert d["label"] == WHATIF_LABEL and d["persisted"] is False
    assert tree_digest(watched) == before                       # nothing on disk changed
    assert ok(client, run_url("/rounds/12"))["round"] == stored  # stored round unchanged
    c07 = next(x for x in d["clients"] if x["client_id"] == "c07")
    assert c07["stored"]["excluded"] is True and c07["whatif"]["excluded"] is False
    assert c07["whatif"]["weight"] > 0 and c07["stored"]["weight"] == 0.0
    c00 = next(x for x in d["clients"] if x["client_id"] == "c00")
    assert c00["whatif"]["excluded"] and "T_mem_below_T_min" in c00["whatif"]["exclusion_reasons"]
    c01 = next(x for x in d["clients"] if x["client_id"] == "c01")
    assert "whatif_forced_exclusion" in c01["whatif"]["exclusion_reasons"]
    assert abs(sum(x["whatif"]["weight"] for x in d["clients"]) - 1.0) < 1e-9
    assert d["thresholds_used"]["p_thr"] is not None and d["thresholds_used"]["T_min"] is not None
    assert client.post("/api/whatif", json={**body, "trust": {"nope": 0.5}}).status_code == 400


def test_whatif_all_excluded_falls_back_like_the_real_rule(client):
    ids = ok(client, run_url("/rounds/12"))["round"]["client_ids"]
    d = client.post("/api/whatif", json={"set": RUN[0], "run_id": RUN[1], "round": 12,
                                         "force_excluded": ids}).json()
    assert d["fallback_previous_model"] is True
    assert all(x["whatif"]["weight"] == 0.0 for x in d["clients"])


# ------------------------------------------------------------------------------- security / read-only
def test_api_is_read_only_and_exposes_nothing_outside_results(client):
    schema = ok(client, "/openapi.json")
    methods = {m for p in schema["paths"].values() for m in p}
    assert methods <= {"get", "post"}
    posts = sorted(p for p, v in schema["paths"].items() if "post" in v)
    # /api/whatif (P7) recomputes weights for a hypothetical input; /api/demo/run (P9) starts an in-memory
    # demonstration run. Both are computations, neither writes an artifact, and no other POST may exist.
    assert posts == ["/api/demo/run", "/api/whatif"], posts
    assert not any(p.startswith("/api/demo") and "post" in v
                   for p, v in schema["paths"].items() if p != "/api/demo/run"), \
        "a second POST appeared under the demonstration path"
    for verb in ("put", "delete", "patch"):
        assert getattr(client, verb)(run_url()).status_code in (404, 405)
    for bad in ("..%2F..%2Fetc%2Fpasswd", "../../etc", "c:\\windows", "main.json"):
        assert client.get(f"/api/runs/main/{bad}").status_code in (400, 404), bad
        assert client.get(f"/api/runs/main/{bad}/rounds").status_code in (400, 404), bad
    assert client.get("/api/runs/..%2F..%2F/x").status_code in (400, 404)


def test_responses_contain_no_private_filesystem_path(client):
    pat = re.compile(r"/home/|/root/|/Users/|[A-Za-z]:\\\\")
    served_root = str(ROOT.resolve())
    for url in [run_url(), run_url("/rounds/12"), run_url("/ledger"), run_url("/ledger/verification"),
                run_url("/trust"), run_url("/coordination"), run_url("/gnn"), "/api/health",
                "/api/evaluation/summary", "/api/calibration", "/api/ledgers", "/api/runs"]:
        body = client.get(url).text
        assert not pat.search(body), url
        # and the directory the API is actually serving from, whatever it is called: a stored artifact can
        # hold an absolute path, so this must hold for a copy in any location
        assert served_root not in body, url


def test_no_raw_model_parameters_are_exposed(client):
    for url in [run_url("/rounds/12"), run_url("/ledger"), run_url("/aggregation")]:
        body = client.get(url).text
        for bad in ('"delta"', "state_dict", ".pt\"", "parameter_layout"):
            assert bad not in body, (url, bad)
    body = client.get(run_url("/rounds/12")).text
    assert "update_sha256" in body                               # digests are what is exposed


# ------------------------------------------------------------------------------- dashboards
def frontend_files():
    return sorted(p for p in (DASH / "src").rglob("*") if p.suffix in (".jsx", ".js"))


@pytest.mark.skipif(not DASH.exists(), reason="dashboard sources not present")
def test_every_api_path_used_by_the_dashboards_exists(client):
    schema = ok(client, "/openapi.json")["paths"]
    templates = [re.sub(r"\{[^}]+\}", "{}", p) for p in schema]
    used = set()
    for f in frontend_files():
        text = f.read_text()
        for m in re.finditer(r"['\"`](/api/[^'\"`$]*)", text):
            if m.group(1).endswith("/"):
                continue                      # truncated at a ${...} template; handled by the patterns below
            used.add(m.group(1))
        for m in re.finditer(r"\$\{base\}(/[A-Za-z0-9/_]*)", text):
            used.add("/api/runs/{}/{}" + m.group(1))
        # P9 demonstration pages: /api/demo/runs/${d.token}/<view>
        for m in re.finditer(r"/api/demo/runs/\$\{[^}]+\}(/[A-Za-z0-9/_]*)", text):
            used.add("/api/demo/runs/{}" + m.group(1))
    assert used, "no API paths found in the dashboard sources"
    for u in used:
        norm = re.sub(r"\$\{[^}]+\}", "{}", u).rstrip("/")
        norm = re.sub(r"/api/evaluation/export/\{\}\.csv", "/api/evaluation/export/{}.csv", norm)
        assert any(t.rstrip("/") == norm for t in templates), f"dashboard calls unknown API path {u}"


@pytest.mark.skipif(not DASH.exists(), reason="dashboard sources not present")
def test_dashboards_contain_no_hard_coded_experimental_value():
    """The same rule the npm audit script enforces, checked here so the suite is self-contained."""
    allowed = {"0.0", "1.0", "0.25", "0.5", "0.75", "0.8", "0.1", "0.2", "0.3", "0.4", "0.45", "0.05", "0.6",
               "0.7", "0.9", "0.35", "0.82", "0.78", "0.72", "0.74", "0.76", "0.95", "0.85", "0.667", "2.5",
               "3.5", "1.5", "1.6", "2.8", "4.5", "1.25", "1.4", "1.1"}
    bad = []
    for f in frontend_files():
        for i, line in enumerate(f.read_text().splitlines(), 1):
            code = re.sub(r"//.*$", "", line)
            if code.lstrip().startswith("*"):
                continue
            for m in re.finditer(r"(?<![\w.])(\d+\.\d+)(?![\w.])", code):
                if m.group(1) not in allowed:
                    bad.append(f"{f.relative_to(DASH)}:{i} {m.group(1)} -> {code.strip()[:80]}")
            for m in re.finditer(r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*-?\d+\.\d+", code):
                bad.append(f"{f.relative_to(DASH)}:{i} literal assignment {m.group(1)}")
    assert not bad, "hard-coded values in the dashboard source:\n" + "\n".join(bad)


@pytest.mark.skipif(not (DASH / "scripts/check-no-hardcoded-results.mjs").exists() or not shutil.which("node"),
                    reason="node not available")
def test_npm_hardcoded_audit_script_passes():
    r = subprocess.run(["node", "scripts/check-no-hardcoded-results.mjs"], cwd=DASH, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(not DASH.exists(), reason="dashboard sources not present")
def test_dashboards_are_two_separate_applications_with_the_required_pages():
    pkg = json.loads((DASH / "package.json").read_text())
    assert "react" in pkg["dependencies"] and "vite" in pkg["devDependencies"]
    for entry in ("index.html", "main.html", "eval.html"):
        assert (DASH / entry).exists(), entry
    cfg = (DASH / "vite.config.js").read_text()
    assert "main.html" in cfg and "eval.html" in cfg                 # separate bundles
    main_app = (DASH / "src/main/App.jsx").read_text()
    for page in ("Overview", "Workflow", "Rounds", "Trust", "Coordination", "Gnn", "Decision", "Blockchain",
                 "WhatIf"):
        assert f"pages/{page}.jsx" in main_app, page
        assert (DASH / f"src/main/pages/{page}.jsx").exists(), page
    # P15 reduced the user-facing evaluation to the combined proposed model's performance, so the
    # comparison pages no longer exist. The stored artifacts and every evaluation endpoint are unchanged
    # and are asserted elsewhere (test_p15.py).
    eval_app = (DASH / "src/eval/App.jsx").read_text()
    assert "pages/Performance.jsx" in eval_app
    assert sorted(p.name for p in (DASH / "src/eval/pages").glob("*.jsx")) == ["Performance.jsx"]


@pytest.mark.skipif(not DASH.exists(), reason="dashboard sources not present")
def test_dashboard_wording_and_labels():
    src = "\n".join(p.read_text() for p in frontend_files())
    assert "simulated hash-linked blockchain ledger" in src.lower()
    assert "production" in src.lower() and "decentralized" in src.lower()
    whatif = (DASH / "src/main/pages/WhatIf.jsx").read_text()
    assert "not an experimental result" in whatif
    assert "Not available for this experiment" in (DASH / "src/lib/format.js").read_text()
    gt = (DASH / "src/lib/ui.jsx").read_text()
    assert "Ground truth — evaluation only" in gt
    coord = (DASH / "src/main/pages/Coordination.jsx").read_text()
    assert "No coordinated group detected in this run." in coord


@pytest.mark.skipif(not (DASH / "dist").is_dir(), reason="dashboards not built")
def test_built_dashboards_are_served_read_only():
    c = TestClient(create_app(ROOT, serve_dashboards=True))
    for url in ("/", "/main.html", "/eval.html"):
        r = c.get(url)
        assert r.status_code == 200 and "<div id=\"root\">" in r.text or url == "/"
    assert c.get("/api/health").status_code == 200                   # /api still wins over the static mount
    assert c.put("/main.html").status_code in (404, 405)


IMPORT_RE = re.compile(r"^import\s+(.+?)\s+from\s+['\"]([^'\"]+)['\"]", re.M)


def import_statements(text):
    """(spec, module) for each import, with multi-line brace lists joined onto one line first."""
    flat = re.sub(r"\{[^}]*\}", lambda m: " ".join(m.group(0).split()), text, flags=re.S)
    return IMPORT_RE.findall(flat)


def bound_names(spec):
    default, named = None, set()
    d = re.match(r"^([A-Za-z_$][\w$]*)\s*(?:,|$)", spec.strip())
    if d:
        default = d.group(1)
    br = re.search(r"\{([^}]*)\}", spec)
    if br:
        named = {x.strip().split(" as ")[-1].strip() for x in br.group(1).split(",") if x.strip()}
    return default, named


@pytest.mark.skipif(not DASH.exists(), reason="dashboard sources not present")
def test_every_named_import_in_the_dashboards_resolves():
    """Catches the common runtime break a bundler will not report: importing a name a module does not export."""
    exports = {}
    for f in frontend_files():
        text = f.read_text()
        names = set(re.findall(r"^export\s+(?:async\s+)?(?:function\*?|const|let|var|class)\s+"
                               r"([A-Za-z_$][\w$]*)", text, re.M))
        names |= {n.strip().split(" as ")[-1].strip()
                  for m in re.findall(r"^export\s*\{([^}]*)\}", text, re.M) for n in m.split(",") if n.strip()}
        if re.search(r"^export\s+default\s", text, re.M):
            names.add("default")
        exports[f.resolve()] = names
    problems = []
    for f in frontend_files():
        for spec, mod in import_statements(f.read_text()):
            if not mod.startswith("."):
                continue                                        # third-party package
            target = (f.parent / mod).resolve()
            if target.suffix == "":
                for ext in (".jsx", ".js"):
                    if target.with_suffix(ext).exists():
                        target = target.with_suffix(ext)
                        break
            if target.suffix == ".css":
                continue
            if not target.exists():
                problems.append(f"{f.relative_to(DASH)}: missing module {mod}")
                continue
            have = exports.get(target, set())
            default, named = bound_names(spec)
            if default and "default" not in have:
                problems.append(f"{f.relative_to(DASH)}: {mod} has no default export (imported as {default})")
            for n in named:
                if n not in have:
                    problems.append(f"{f.relative_to(DASH)}: '{n}' is not exported by {mod}")
    assert not problems, "unresolved imports:\n" + "\n".join(problems)


@pytest.mark.skipif(not DASH.exists(), reason="dashboard sources not present")
def test_every_component_used_in_a_page_is_imported():
    """A capitalised JSX tag must be imported, defined, or locally bound in the same file."""
    problems = []
    for f in frontend_files():
        if f.suffix != ".jsx":
            continue
        text = f.read_text()
        known = set()
        for spec, _ in import_statements(text):
            default, named = bound_names(spec)
            if default:
                known.add(default)
            known |= named
        known |= set(re.findall(r"(?:function|const|let|var|class)\s+([A-Z][\w$]*)", text))
        # names bound by destructuring, e.g. PAGES.map(([p, , C]) => <C />)
        known |= {n.strip() for pat in re.findall(r"[\[{]([^\[\]{}]*)[\]}][\s)]*(?:=>|=)", text)
                  for n in pat.split(",") if re.fullmatch(r"[A-Z][\w$]*", n.strip())}
        for tag in set(re.findall(r"<([A-Z][\w$.]*)", text)):
            if tag.split(".")[0] not in known:
                problems.append(f"{f.relative_to(DASH)}: <{tag}> is neither imported nor defined")
    assert not problems, "unresolved components:\n" + "\n".join(problems)


# ------------------------------------------------------------------ URL construction (P8 regression)
def test_every_dashboard_request_path_resolves_to_a_real_api_route():
    """Regression guard for the /api/api/... defect.

    The dashboards build each URL as `${API}${path}`, where every call site passes a path that already begins
    with /api. This extracts every literal and templated path from the dashboard source, applies the same
    construction the client applies, and requires each result to match a route the FastAPI app actually serves.
    With API set to '/api' the constructed paths were '/api/api/...' and every one of them 404'd.
    """
    import re

    from fdia.api.app import create_app

    src_dir = ROOT / "dashboard/src"
    api_js = (src_dir / "lib/api.js").read_text()

    prefix = re.search(r"^export const API = '([^']*)'", api_js, re.M)
    assert prefix, "the API prefix constant was not found in dashboard/src/lib/api.js"
    prefix = prefix.group(1)

    # the concrete values the templates resolve to at runtime
    base = "/api/runs/main/M8_C_coordinated_K10_iid_s100_144d10fe"
    subs = {"base": base, "round": "12", "client": "c00", "name": "method_summary",
            "sel.set": "main", "sel.run_id": "M8_C_coordinated_K10_iid_s100_144d10fe",
            # P9 demonstration pages
            "d.token": "0" * 16, "token": "0" * 16, "sel": "12", "rnd": "12"}

    def resolve(raw: str) -> str:
        out = raw
        for expr in re.findall(r"\$\{([^}]*)\}", raw):
            key = expr.strip()
            assert key in subs, f"unhandled template expression ${{{key}}} in a dashboard request path"
            out = out.replace("${" + expr + "}", subs[key])
        return out

    subs["API"] = prefix
    call_paths, builder_urls = set(), set()           # call sites need the prefix; builders already carry it
    for f in sorted(src_dir.rglob("*.js")) + sorted(src_dir.rglob("*.jsx")):
        text = f.read_text()
        if f.name == "api.js":
            for m in re.finditer(r"=>\s*`([^`]*)`", text):          # exportUrl and any other URL builder
                builder_urls.add(resolve(m.group(1)))
            continue
        for m in re.finditer(r"\b(?:useApi|get|post)\(\s*(?:[^,()]*?\?\s*)?(['\"`])([^'\"`]*)\1", text):
            raw = m.group(2)
            if raw.startswith("/") or raw.startswith("${"):
                call_paths.add(resolve(raw))
    assert len(call_paths) >= 25, f"expected the dashboards' request paths; got {sorted(call_paths)}"
    assert builder_urls, "no URL builder was found in dashboard/src/lib/api.js"

    # The OpenAPI schema is the authoritative route table: unlike app.routes it also lists routes that were
    # added through an APIRouter, such as the P9 demonstration path.
    patterns = [(re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + "$"), path)
                for path in create_app(ROOT).openapi()["paths"]]

    urls = sorted({f"{prefix}{p}" for p in call_paths} | builder_urls)
    unresolved = [u for u in urls if not any(rx.match(u) for rx, _ in patterns)]
    assert not unresolved, ("these constructed dashboard URLs match no API route "
                            f"(API prefix is {prefix!r}): {unresolved}")

    # and the defect itself, stated directly: the api segment must never appear twice
    seg = "/api"
    assert not any(u.startswith(seg + seg) for u in urls)
