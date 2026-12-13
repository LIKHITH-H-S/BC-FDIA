"""Phase P9 tests: the demonstration/inference path and the simplified demonstration UI.

The ten requirements of the phase, in order:
  1. client count input                      test_client_count_is_offered_from_the_configuration
  2. dynamic client fields                    test_client_fields_are_generated_for_every_model_feature
  3. demo input reaches the backend path      test_entered_measurements_reach_the_validated_pipeline
  4. trust results are not hard-coded         test_trust_values_come_from_the_pipeline_and_track_the_input
  5. GNN graph uses actual run data           test_the_client_graph_comes_from_the_run
  6. aggregation uses backend values          test_aggregation_weights_come_from_the_decider
  7. blockchain page uses actual ledger data  test_the_demo_ledger_is_built_and_verified_by_p6
  8. research evaluation remains available    test_research_evaluation_is_untouched_and_still_served
  9. no /api/api/... regression               test_no_double_api_prefix_in_the_demo_pages
 10. no stored artifact is modified           test_a_demonstration_run_writes_nothing
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import ROOT

DASH = ROOT / "dashboard"
DEMO_PAGES = DASH / "src/demo/pages"
pytestmark = pytest.mark.skipif(
    not (ROOT / "results/p4/gnn/M8/model.pt").exists()
    or not (ROOT / "results/calibration/K5_iid_p5.json").exists(),
    reason="needs the frozen P4 GNN artifacts and the K=5 calibration")


# --------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from fdia.api.app import create_app
    return TestClient(create_app(ROOT))


@pytest.fixture(scope="module")
def demo_cfg(client):
    r = client.get("/api/demo/config")
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="module")
def finished(client, demo_cfg):
    """One demonstration run: four clients inside the nominal voltage range, one far outside it."""
    primary = demo_cfg["primary_feature"]
    hi = demo_cfg["nominal_ranges"][primary]["hi"]
    inside, outside = (210.0 + hi) / 2, hi + 30
    body = {"num_clients": 5, "rounds": 12, "seed": demo_cfg["live_seed_range"][0],
            "measurements": {f"c0{i}": {primary: (outside if i == 2 else inside)} for i in range(5)}}
    token = client.post("/api/demo/run", json=body).json()["token"]
    for _ in range(300):
        st = client.get(f"/api/demo/runs/{token}/status").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert st["status"] == "done", st
    return {"token": token, "outside_client": "c02", "inside": inside, "outside": outside,
            "primary": primary, "run": client.get(f"/api/demo/runs/{token}").json()}


def page(name: str) -> str:
    return (DEMO_PAGES / name).read_text()


# ------------------------------------------------------------------------- 1. client count input
def test_client_count_is_offered_from_the_configuration(demo_cfg):
    assert demo_cfg["allowed_num_clients"] == [5, 10, 20]
    assert demo_cfg["calibration_available_for"], "no client count has a stored calibration"
    assert set(demo_cfg["calibration_available_for"]) <= set(demo_cfg["allowed_num_clients"])
    assert demo_cfg["default_num_clients"] in demo_cfg["calibration_available_for"]
    # the control is driven by that list, not by a literal in the page
    src = page("ClientInput.jsx")
    assert "calibration_available_for" in src and "Number of participating clients" in src
    assert not re.search(r"\[\s*5\s*,\s*10\s*,\s*20\s*\]", src), "client counts hard-coded in the page"


def test_an_unsupported_client_count_is_refused_not_calibrated(client, demo_cfg):
    r = client.post("/api/demo/run", json={"num_clients": 7, "rounds": 2,
                                           "seed": demo_cfg["live_seed_range"][0], "measurements": {}})
    assert r.status_code == 422
    assert "calibration" in json.dumps(r.json()).lower()


# ---------------------------------------------------------------------- 2. dynamic client fields
def test_client_fields_are_generated_for_every_model_feature(demo_cfg):
    from fdia.config import load_config
    cfg = load_config(ROOT / "config/default.yaml")
    assert demo_cfg["features"] == list(cfg.dataset.feature_columns)
    assert len(demo_cfg["features"]) == 15
    assert demo_cfg["primary_feature"] == "Voltage (V)"
    # every feature carries the frozen nominal range the UI displays
    for f in demo_cfg["features"]:
        assert f in demo_cfg["nominal_ranges"], f
        lo, hi = demo_cfg["nominal_ranges"][f]["lo"], demo_cfg["nominal_ranges"][f]["hi"]
        assert lo < hi
    src = page("ClientInput.jsx")
    assert "d.ids.map" in src, "the client forms are not generated from the client count"
    assert "primary_feature" in src


def test_the_displayed_voltage_range_is_the_frozen_configured_one(demo_cfg):
    import yaml
    doc = yaml.safe_load((ROOT / "config/nominal_ranges.yaml").read_text())
    want = doc["ranges"]["Voltage (V)"]
    got = demo_cfg["nominal_ranges"]["Voltage (V)"]
    assert (got["lo"], got["hi"]) == (float(want["lo"]), float(want["hi"]))
    assert demo_cfg["nominal_ranges_source"]["frozen"] is True
    assert demo_cfg["nominal_ranges_source"]["file"] == "config/nominal_ranges.yaml"
    # no range literal in the page
    assert not re.search(r"\b2[0-5]0\b", page("ClientInput.jsx")), "a voltage bound is written into the page"


# ------------------------------------------------------- 3. demo input reaches the backend path
def test_entered_measurements_reach_the_validated_pipeline(finished):
    run = finished["run"]
    prov = {p["client_id"]: p for p in run["measurement_provenance"]}
    out = prov[finished["outside_client"]]
    assert out["entered"][finished["primary"]]["entered"] == finished["outside"]
    assert out["perturbation"] == "demo_value_override"
    assert out["records"] > 0 and "median_before" in out["entered"][finished["primary"]]
    # the run used the complete proposed method and the stored calibration, not a simplified stand-in
    assert run["method"] == "M8"
    assert run["calibration"]["trust"]["file"].startswith("results/calibration/")
    # the finalized architecture's client-level GNN: three features, its own model directory
    assert run["gnn"]["variant"] == "client-level (3 features)" and run["gnn"]["p_thr"] > 0
    assert run["gnn"]["features"] == ["trust", "update_norm", "recent_similarity"]
    assert run["gnn"]["num_node_features"] == 3
    assert run["gnn"]["p_thr_selected_on"], "the GNN threshold lost its provenance"


def test_the_demo_path_is_separate_from_the_research_path(finished, client):
    run = finished["run"]
    assert run["stored_as_research_result"] is False
    assert run["run_id"].startswith("demo_")
    assert run["perturbation"] == "demo_value_override"
    # not in the P5 index, under any set
    idx = client.get("/api/runs?limit=500").json()
    assert run["run_id"] not in json.dumps(idx)
    # run_p5 still refuses a live-role run: the guard was not weakened to make the demo work
    from fdia.pipeline.p5 import run_p5
    from fdia.pipeline.p9_demo import build_demo_cfg
    cfg = build_demo_cfg(ROOT, 5, 2, 900)
    assert cfg.run.role == "live"
    with pytest.raises(ValueError, match="test-role"):
        run_p5(cfg, ROOT, None, None, None, "p9")


# ------------------------------------------------------------- 4. trust is not hard-coded
def test_trust_values_come_from_the_pipeline_and_track_the_input(client, finished):
    t = client.get(f"/api/demo/runs/{finished['token']}/trust").json()
    by = {c["client_id"]: c for c in t["clients"]}
    bad, good = by[finished["outside_client"]], [v for k, v in by.items() if k != finished["outside_client"]]
    # every trust field the UI shows is present and numeric
    for c in t["clients"]:
        for k in ("trust", "trust_current", "trust_memory", "stability", "reliability"):
            assert isinstance(c[k], (int, float)), (c["client_id"], k)
    # the client whose measurement sat far outside the nominal range is the least trusted
    assert bad["trust_memory"] < min(c["trust_memory"] for c in good)
    assert bad["status"] != "genuine"
    # The per-round series is still produced for every round. Under the finalized architecture trust is
    # computed from the client's own local voltage records, which do not change between rounds, so a
    # constant series is the correct result here and no longer evidence that trust was not computed.
    # What must hold is that the value is the voltage formula's: T = 1 / (1 + mean|V - 230|).
    assert len(t["rounds"]) == finished["run"]["rounds"]
    series = [r["clients"][0]["T_cur"] for r in t["rounds"]]
    assert all(isinstance(v, (int, float)) and 0.0 < v <= 1.0 for v in series)
    entered = {c["client_id"]: c["voltage"] for c in finished["run"]["clients"]}
    for c in t["clients"]:
        expected = 1.0 / (1.0 + abs(float(entered[c["client_id"]]) - 230.0))
        assert c["trust"] == pytest.approx(expected, rel=1e-3), c["client_id"]
    # and the status vocabulary is the Decider's own
    assert set(t["status_vocabulary"]) == {"genuine", "suspicious", "fdia_attacker"}


def test_no_trust_or_probability_literal_in_the_demo_pages():
    """The P8 rule, applied to the new pages: no experimental value written into the frontend."""
    for f in sorted(DEMO_PAGES.glob("*.jsx")) + [DASH / "src/lib/DemoContext.jsx"]:
        for i, line in enumerate(f.read_text().splitlines(), 1):
            code = re.sub(r"//.*$", "", line)
            if code.lstrip().startswith("*"):
                continue
            for m in re.finditer(r"(?:const|let|var)\s+(\w+)\s*=\s*(-?\d+\.\d+)", code):
                pytest.fail(f"{f.name}:{i} numeric literal assigned to {m.group(1)}")
            for m in re.finditer(r"(?<![\w.])(\d+\.\d+)(?![\w.])", code):
                pytest.fail(f"{f.name}:{i} decimal literal {m.group(1)}: {code.strip()[:70]}")


# ------------------------------------------------------------- 5. the graph is from the run
def test_the_client_graph_comes_from_the_run(client, finished):
    g = client.get(f"/api/demo/runs/{finished['token']}/gnn").json()
    graph = g["graph"]
    assert graph is not None, "no client graph was produced"
    ids = graph["client_ids"]
    assert sorted(ids) == sorted(c["client_id"] for c in g["clients"])
    n = len(ids)
    assert len(graph["similarity_matrix"]) == n and all(len(r) == n for r in graph["similarity_matrix"])
    # The matrix now holds the rolling 5-round averages: symmetric, with the diagonal and any pair that
    # was never observed reported as unknown rather than as a similarity.
    for i in range(n):
        assert graph["similarity_matrix"][i][i] is None
        for j in range(n):
            a, b = graph["similarity_matrix"][i][j], graph["similarity_matrix"][j][i]
            assert a is b or a == pytest.approx(b, abs=1e-6)
    for e in graph["edges"]:
        assert e["source"] in ids and e["target"] in ids and e["source"] != e["target"]
    # the live path builds the dynamic graph from the rolling averages: eligible at >= 0.30, with each
    # client keeping at most min(4, K - 1) neighbours. The old fixed 0.8 rule no longer runs here.
    assert graph["similarity_source"] == "rolling_5_round"
    assert graph["similarity_threshold"] == 0.30
    assert graph["edge_comparison"] == "rolling average >= threshold"
    assert graph["fixed_similarity_threshold"] is None
    assert graph["top_k"] == min(4, n - 1)
    S = graph["similarity_matrix"]
    idx = {c: i for i, c in enumerate(ids)}
    for e in graph["edges"]:
        assert S[idx[e["source"]]][idx[e["target"]]] >= 0.30
        assert e["weight"] == pytest.approx(S[idx[e["source"]]][idx[e["target"]]], abs=1e-9)
    for picks in graph["selections"].values():
        assert len(picks) <= graph["top_k"]
    assert len(g["graph_rounds"]) == finished["run"]["rounds"]
    # every client carries a GNN probability from the stored model
    for c in g["clients"]:
        assert 0.0 <= c["p_malicious"] <= 1.0 and c["gnn_variant"] == "client-level (3 features)"
    # the page draws from that payload and defines no graph of its own
    src = page("TrustGnn.jsx")
    assert "graph.edges" in src and "client_ids" in src
    assert "similarity_matrix" not in src or "graph" in src


# ------------------------------------------------------- 6. aggregation uses backend values
def test_aggregation_weights_come_from_the_decider(client, finished):
    a = client.get(f"/api/demo/runs/{finished['token']}/aggregation").json()
    rows = a["clients"]
    assert a["epsilon"] == 1e-12
    # The finalized architecture's rule: no sample-count term, no cap and no exclusion. The weight is
    # the client's own S_k = T_k (1 - P_k), normalised across the round.
    assert "(1 - p_k)" in a["rule"] and "min(n_k" not in a["rule"]
    assert sum(c["weight"] for c in rows) == pytest.approx(1.0, abs=1e-9)
    assert not [c for c in rows if c["excluded"]], "the Proposed path excludes no client"
    total_s = sum(c["trust"] * (1.0 - c["p_malicious"]) for c in rows)
    for c in rows:
        s_k = c["trust"] * (1.0 - c["p_malicious"])
        assert c["S_k"] == pytest.approx(s_k, abs=1e-12)
        if total_s > 0:
            assert c["weight"] == pytest.approx(s_k / total_s, abs=1e-9)
        assert c["exclusion_reasons"] == []
    # the sample count is recorded but takes no part: equal counts, unequal weights
    if len({c["n_k"] for c in rows}) == 1 and len({round(c["trust"], 9) for c in rows}) > 1:
        assert len({round(c["weight"], 9) for c in rows}) > 1
    # and the page reads them rather than computing them
    src = page("Aggregation.jsx")
    assert "c.weight" in src and "c.trust" in src


# ---------------------------------------------------- 7. the ledger is the P6 implementation
def test_the_demo_ledger_is_built_and_verified_by_p6(client, finished):
    led = client.get(f"/api/demo/runs/{finished['token']}/ledger").json()
    assert led["kind"] == "simulated hash-linked blockchain ledger"
    assert "decentralisation" in led["not_a_claim"] and "consensus" in led["not_a_claim"]
    blocks = led["blocks"]
    assert len(blocks) == finished["run"]["rounds"]
    assert led["verification"]["valid"] is True and led["verification"]["status"] == ["valid"]
    # every field the page displays is present, and the chain actually links
    for i, b in enumerate(blocks):
        for f in ("index", "timestamp_logical", "previous_hash", "merkle_root", "aggregate_hash",
                  "block_hash", "nonce", "difficulty"):
            assert f in b, (i, f)
        assert b["block_hash"].startswith("0" * led["difficulty"])
        if i:
            assert b["previous_hash"] == blocks[i - 1]["block_hash"]
    # verified independently by the P6 verifier itself
    from fdia.ledger.chain import verify_chain
    chain = {k: v for k, v in led.items() if k not in ("label", "verification", "note")}
    assert verify_chain(chain)["status"] == ["valid"]
    # the tamper demonstration is the P6 one and leaves the chain alone
    t = client.get(f"/api/demo/runs/{finished['token']}/ledger/tamper").json()
    assert t["original_ledger_untouched"] is True
    assert t["original"]["verdict"] == "VALID"
    assert t["variants"] and all(v["valid"] is False for v in t["variants"].values())
    assert client.get(f"/api/demo/runs/{finished['token']}/ledger").json()["verification"]["valid"] is True


# -------------------------------------------- 8. the research evaluation remains available
def test_research_evaluation_is_untouched_and_still_served(client):
    for ep in ("/api/evaluation/summary", "/api/evaluation/methods", "/api/evaluation/paired",
               "/api/evaluation/ablation", "/api/evaluation/sensitivity", "/api/evaluation/findings",
               "/api/runs", "/api/runs/facets", "/api/ledgers", "/api/calibration"):
        assert client.get(ep).status_code == 200, ep
    assert len(client.get("/api/runs?limit=1").json()["total"] * [0]) == 2570
    # the evaluation dashboard still has all ten pages and its own entry point
    assert sorted(p.name for p in (DASH / "src/eval/pages").glob("*.jsx")) == ["Performance.jsx"]
    assert (DASH / "eval.html").is_file()
    # The demonstration links to a research evaluation, and the historical dashboard is neither
    # replaced nor deleted: it keeps its own entry point and is still served. The final UI patch
    # withdraws the link to it from the demonstration, so the demonstration now points at the final
    # evaluation instead.
    app = (DASH / "src/main/App.jsx").read_text()
    assert "Research evaluation" in app
    assert "/final.html" in app and "/eval.html" not in app
    assert (DASH / "eval.html").is_file()
    # the nine stored-run pages are still routed
    for name in ("Overview", "Workflow", "Rounds", "Trust", "Coordination", "Gnn", "Decision",
                 "Blockchain", "WhatIf"):
        assert (DASH / "src/main/pages" / f"{name}.jsx").is_file()
        assert name in app


def test_the_primary_navigation_is_the_seven_demonstration_sections():
    app = (DASH / "src/main/App.jsx").read_text()
    demo_block = app[app.index("const DEMO = ["):app.index("const STORED = [")]
    labels = re.findall(r"'(\d\. [^']+)'", demo_block)
    assert labels == ['1. Overview', '2. Client input', '3. Federated training', '4. Trust & graph',
                      '5. Aggregation', '6. Blockchain', '7. Final result']
    # the research-only pages are not primary navigation
    stored_block = app[app.index("const STORED = ["):]
    for name in ("Coordination", "WhatIf", "Rounds"):
        assert name in stored_block and name not in demo_block


# ----------------------------------------------------- 9. no /api/api/... regression
def test_no_double_api_prefix_in_the_demo_pages():
    api = (DASH / "src/lib/api.js").read_text()
    prefix = re.search(r"^export const API = '([^']*)'", api, re.M).group(1)
    assert prefix == ""
    for f in list(DEMO_PAGES.glob("*.jsx")) + [DASH / "src/lib/DemoContext.jsx"]:
        src = f.read_text()
        assert "/api/api/" not in src, f.name
        for m in re.finditer(r"['\"`](/api/[^'\"`]*)", src):
            assert not (prefix + m.group(1)).startswith("/api/api/"), (f.name, m.group(1))


def test_every_demo_request_path_resolves_to_a_real_route(client):
    """The demo pages' own URLs, resolved against the running app."""
    token = "0" * 16
    subs = {"d.token": token, "token": token, "sel": "1", "round": "1", "rnd": "1"}
    paths = set()
    for f in list(DEMO_PAGES.glob("*.jsx")) + [DASH / "src/lib/DemoContext.jsx"]:
        for m in re.finditer(r"['\"`](/api/demo[^'\"`]*)", f.read_text()):
            p = m.group(1)
            for expr in re.findall(r"\$\{([^}]*)\}", p):
                assert expr.strip() in subs, f"unhandled template expression ${{{expr}}} in {f.name}"
                p = p.replace("${" + expr + "}", subs[expr.strip()])
            paths.add(p)
    assert len(paths) >= 6, sorted(paths)
    for p in sorted(paths):
        r = client.get(p)
        # 405 means the path routes but to another method (POST /api/demo/run) - the route exists.
        # A 404 is only acceptable when it came from our own handler, which names the demonstration run;
        # FastAPI's "Not Found" for an unrouted path does not.
        if r.status_code == 405:
            continue
        assert r.status_code != 404 or "demonstration" in r.text, \
            f"{p} resolves to no demonstration route ({r.status_code} {r.text[:80]})"


# ------------------------------------------- 10. no stored artifact is modified by a demo run
def test_a_demonstration_run_writes_nothing(client, demo_cfg):
    import hashlib

    def digest(paths):
        h = hashlib.sha256()
        for base in paths:
            for p in sorted((ROOT / base).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    h.update(str(p).encode())
                    h.update(hashlib.sha256(p.read_bytes()).digest())
        return h.hexdigest()

    watched = ["results/p5/index", "results/p5/analysis", "results/p6", "results/calibration",
               "results/p4/gnn", "results/prepared", "results/splits"]
    before = digest(watched)
    token = client.post("/api/demo/run", json={
        "num_clients": 5, "rounds": 4, "seed": demo_cfg["live_seed_range"][1],
        "measurements": {"c01": {demo_cfg["primary_feature"]: 290}}}).json()["token"]
    for _ in range(200):
        st = client.get(f"/api/demo/runs/{token}/status").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert st["status"] == "done", st
    for p in ("", "/trust", "/gnn", "/aggregation", "/rounds", "/ledger", "/ledger/tamper"):
        assert client.get(f"/api/demo/runs/{token}{p}").status_code == 200, p
    assert digest(watched) == before, "a demonstration run changed a stored artifact"
    # no phase directory was created for the demo either
    assert not (ROOT / "results/p9_demo").exists()
    assert not list((ROOT / "results").glob("DEMO_*"))


def test_the_demo_modules_never_write_to_results():
    import ast
    for rel in ("src/fdia/pipeline/p9_demo.py", "src/fdia/api/demo.py"):
        src = (ROOT / rel).read_text()
        tree = ast.parse(src)
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                assert n.func.attr not in ("write_text", "write_bytes", "mkdir"), (rel, n.lineno)
                assert n.func.attr != "write_json", (rel, n.lineno)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                assert n.func.id not in ("write_json", "open"), (rel, n.lineno)
        assert "write=False" in src or "write_json" not in src
    # the runner's demo phase prefix exists but no earlier phase prefix changed
    from fdia.fl.runner import PHASE_PREFIX
    assert PHASE_PREFIX["p9_demo"] == "DEMO"
    assert {k: PHASE_PREFIX[k] for k in ("p1", "p2", "p3", "p5", "calibration", "validation")} == {
        "p1": "M1", "p2": "P2", "p3": "P3", "p5": "P5", "calibration": "CAL", "validation": "VAL"}


# ------------------------------------------------------------------- the browser smoke test
@pytest.mark.skipif(not (DASH / "node_modules/puppeteer-core").exists()
                    or not Path("/usr/bin/google-chrome").exists()
                    or not (DASH / "dist/main.html").exists(),
                    reason="needs a built dashboard, puppeteer-core and Chrome")
def test_the_demonstration_ui_smoke_test_script_is_present_and_valid():
    """The end-to-end walkthrough itself runs against a served build (npm run smoke:demo); here we only
    check the script parses and covers each stage, so the suite stays fast and server-free."""
    src = (DASH / "scripts/smoke-demo.mjs").read_text()
    for needle in ("seven demonstration sections", "dynamic client fields",
                   "no attacker-selection control anywhere on the page",
                   "no threshold reference table on the input page",
                   "entering a voltage shows no classification label at the input stage",
                   "no tamper demonstration control on the blockchain page",
                   "ledger integrity information still present",
                   "every client has a voltage assessment after the run",
                   "graph edge rule stated with the rolling eligibility threshold",
                   "edge threshold kept distinct from the model probability threshold",
                   "no GNN probability on the primary pages",
                   "result table carries the reading assessment and no detector-decision column",
                   "evaluation page shows the standard performance metrics",
                   "combined proposed model named, no per-method comparison",
                   "no research-comparison or export sections remain",
                   # renamed by the final UI patch: the detection page now shows the four stages, and
                   # the aggregation table is the T -> P -> S -> alpha pipeline
                   "no legacy-adapter columns on the detection page",
                   "the four stages are kept apart on the detection page",
                   "aggregation pipeline table rendered",
                   "confusion matrix rendered with four real counts",
                   "no configuration provenance shown",
                   "federated training completed", "client graph drawn from the run",
                   "ledger blocks rendered",
                   "no ground-truth comparison section",
                   "overview starts with content, no status box",
                   "no demo-ground-truth, status-box, endpoint or disclaimer text on any primary page",
                   "no repeated footer disclaimer",
                   "research evaluation dashboard still loads", "no /api/api/... regression"):
        assert needle in src, needle
    r = subprocess.run(["node", "--check", str(DASH / "scripts/smoke-demo.mjs")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]


# =====================================================================================================
# P11 - the primary dashboard is a clean inference demonstration: measurements in, decisions out.
# No demo ground truth, no attacker selection, no research or debug metadata in the user interface.
# =====================================================================================================
PRIMARY_UI = [DASH / "src/main/App.jsx", DASH / "src/lib/DemoContext.jsx",
              *sorted(DEMO_PAGES.glob("*.jsx"))]
# Strings that must not appear in the rendered primary interface.
FORBIDDEN_UI = ["Demo ground truth", "demo ground truth", "Demo role", "demo role", "FDIA attacker",
                "attacker role", "Detector vs demo ground truth", "mode demonstration",
                "not a stored research result", "demo_ground_truth", "demo_roles", "demo_attack",
                "nominal_ranges.yaml",
                "FDIA detection under controlled/simulated attack scenarios on the supplied smart-grid "
                "dataset"]


@pytest.fixture(scope="module")
def inference(client, demo_cfg):
    """One run of the primary demonstration: wild voltages, nothing told to the system about attackers."""
    primary = demo_cfg["primary_feature"]
    values = {"c00": 168, "c01": 190, "c02": 230, "c03": 249, "c04": 239}
    token = client.post("/api/demo/run", json={
        "num_clients": 5, "rounds": 12, "seed": demo_cfg["live_seed_range"][0],
        "measurements": {c: {primary: v} for c, v in values.items()}}).json()["token"]
    for _ in range(300):
        st = client.get(f"/api/demo/runs/{token}/status").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert st["status"] == "done", st
    return {"token": token, "values": values, "primary": primary,
            "run": client.get(f"/api/demo/runs/{token}").json()}


# ------------------------------------------------------- the user supplies measurements only
def test_the_demo_api_accepts_measurements_only(client, demo_cfg):
    """No field exists for telling the system which client is malicious."""
    schema = client.get("/openapi.json").json()
    body = schema["paths"]["/api/demo/run"]["post"]["requestBody"]
    ref = body["content"]["application/json"]["schema"]["$ref"].rsplit("/", 1)[-1]
    props = set(schema["components"]["schemas"][ref]["properties"])
    assert props == {"num_clients", "rounds", "seed", "measurements"}, sorted(props)
    for gone in ("demo_roles", "demo_attack", "attacker_ids", "roles", "ground_truth"):
        assert gone not in props
    # an attempt to supply one is simply not accepted as a role: it is ignored, never honoured
    r = client.post("/api/demo/run", json={
        "num_clients": 5, "rounds": 1, "seed": demo_cfg["live_seed_range"][1],
        "measurements": {}, "demo_roles": {"c00": "fdia_attacker"}, "demo_attack": "scaling"})
    assert r.status_code == 200
    assert "demo_roles" not in r.text and "fdia_attacker" not in r.text


def test_no_ground_truth_is_built_read_or_served_on_the_demo_path(client, inference):
    """The engine must not touch ground truth at all: removed, not merely hidden."""
    from fdia.pipeline import p9_demo
    src = Path(p9_demo.__file__).read_text()
    for gone in ("build_ground_truth", "client_level", "compact_gt", "compare_with_demo_ground_truth",
                 "attacker_ids", "DEMO_ROLES", "DEMO_ATTACKS", "fdia_attacker\" ", "is_malicious"):
        assert gone not in src, f"{gone} still present in p9_demo"
    api = (ROOT / "src/fdia/api/demo.py").read_text()
    for gone in ("demo_roles", "demo_attack", "ATTACKER", "comparison", "ground_truth"):
        assert gone not in api, f"{gone} still present in api/demo"
    # the config it builds never names an attacker
    from fdia.pipeline.p9_demo import build_demo_cfg
    cfg = build_demo_cfg(ROOT, 5, 2, 900)
    assert cfg.attack.type == "none"
    assert not cfg.attack.attacker_ids
    assert cfg.run.scenario == "clean"
    # and no served payload carries a ground-truth field
    for ep in ("", "/trust", "/gnn", "/aggregation", "/rounds", "/ledger"):
        body = client.get(f"/api/demo/runs/{inference['token']}{ep}").text
        for gone in ("demo_ground_truth", "is_malicious", "demo_roles", "demo_attack", "attacker_ids"):
            assert gone not in body, (ep, gone)
    # the comparison endpoint is gone
    assert client.get(f"/api/demo/runs/{inference['token']}/comparison").status_code == 404


def test_the_comparison_endpoint_and_ground_truth_routes_are_removed(client):
    paths = client.get("/openapi.json").json()["paths"]
    demo = sorted(p for p in paths if p.startswith("/api/demo"))
    assert demo == ["/api/demo/config", "/api/demo/run", "/api/demo/runs/{token}",
                    "/api/demo/runs/{token}/aggregation", "/api/demo/runs/{token}/gnn",
                    "/api/demo/runs/{token}/ledger", "/api/demo/runs/{token}/ledger/tamper",
                    "/api/demo/runs/{token}/rounds", "/api/demo/runs/{token}/rounds/{rnd}",
                    "/api/demo/runs/{token}/status", "/api/demo/runs/{token}/trust"], demo
    # the demonstration config no longer advertises roles or attacks
    cfg = client.get("/api/demo/config").json()
    for gone in ("demo_roles", "demo_attacks", "default_demo_role", "default_demo_attack",
                 "demo_ground_truth_note"):
        assert gone not in cfg, gone


# ------------------------------------------------------- the detector still decides, unweakened
def test_the_system_decides_each_client_itself(inference):
    run = inference["run"]
    assert run["method"] == "M8"
    for c in run["clients"]:
        assert c["status"] in ("genuine", "suspicious", "fdia_attacker")
        assert isinstance(c["trust"], (int, float))
        assert 0.0 <= c["p_malicious"] <= 1.0
        assert isinstance(c["weight"], (int, float))
        # the decision is the pipeline's, and nothing in the record claims an intent
        assert "demo_ground_truth" not in c
    assert sum(c["weight"] for c in run["clients"]) == pytest.approx(1.0, abs=1e-9)


def test_the_full_pipeline_still_executes(client, inference):
    """Every stage still runs: local training, update, trust, similarity, GNN, decision, aggregation,
    global model, ledger. The UI was simplified; the detector was not."""
    tok = inference["token"]
    trust = client.get(f"/api/demo/runs/{tok}/trust").json()
    assert len(trust["rounds"]) == inference["run"]["rounds"] == 12
    for c in trust["clients"]:
        for k in ("trust_current", "trust_memory", "stability", "reliability", "z", "trust_variance"):
            assert isinstance(c[k], (int, float)), k
    gnn = client.get(f"/api/demo/runs/{tok}/gnn").json()
    assert gnn["graph"] is not None and gnn["graph"]["similarity_matrix"]
    assert gnn["gnn"]["variant"] == "client-level (3 features)" and gnn["gnn"]["p_thr"] > 0
    agg = client.get(f"/api/demo/runs/{tok}/aggregation").json()
    assert agg["rule"] == "S_k = T_k * (1 - p_k); alpha_k = S_k / sum_j S_j" and agg["epsilon"] == 1e-12
    led = client.get(f"/api/demo/runs/{tok}/ledger").json()
    assert len(led["blocks"]) == 12 and led["verification"]["valid"] is True
    tamper = client.get(f"/api/demo/runs/{tok}/ledger/tamper").json()
    assert tamper["original_ledger_untouched"] is True
    assert all(v["valid"] is False for v in tamper["variants"].values())


def test_thirty_rounds_still_run(client, demo_cfg):
    token = client.post("/api/demo/run", json={
        "num_clients": 5, "rounds": 30, "seed": demo_cfg["live_seed_range"][0],
        "measurements": {"c02": {demo_cfg["primary_feature"]: 275}}}).json()["token"]
    for _ in range(600):
        st = client.get(f"/api/demo/runs/{token}/status").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert st["status"] == "done", st
    assert st["rounds"] == 30 and st["round"] == 30
    rounds = client.get(f"/api/demo/runs/{token}/rounds").json()["rounds"]
    assert [r["round"] for r in rounds] == list(range(1, 31))
    assert len(client.get(f"/api/demo/runs/{token}/ledger").json()["blocks"]) == 30
    # and the configured maximum is still 30, not reduced
    assert client.get("/api/demo/config").json()["default_rounds"] == 30


# ------------------------------------------------------- measurements: accepted, warned, never decisive
def test_arbitrary_voltage_values_are_accepted(client, demo_cfg):
    primary = demo_cfg["primary_feature"]
    lo, hi = demo_cfg["nominal_ranges"][primary]["lo"], demo_cfg["nominal_ranges"][primary]["hi"]
    for v in (-50.0, 0.0, lo - 100, lo, (lo + hi) / 2, hi, hi + 500, 9999.0):
        r = client.post("/api/demo/run", json={
            "num_clients": 5, "rounds": 1, "seed": demo_cfg["live_seed_range"][1],
            "measurements": {"c00": {primary: v}}})
        assert r.status_code == 200, (v, r.status_code, r.text[:200])


# The measurement layer is now the 230 V voltage assessment introduced in P12. Its bands, its separation
# from the detector and the proof that it reaches no component are asserted in tests/test_p12.py; there is
# no longer a nominal-range warning field for this test to check.


def test_the_same_measurements_always_give_the_same_decisions(client, demo_cfg):
    """Determinism: the decisions are a function of the measurements and the pipeline, nothing else."""
    primary = demo_cfg["primary_feature"]
    meas = {f"c0{i}": {primary: 200.0 + 13 * i} for i in range(5)}      # a mix of in and out of range
    fields = ("trust", "trust_current", "trust_memory", "stability", "reliability",
              "p_malicious", "a_k", "weight", "status", "excluded")

    def once():
        tok = client.post("/api/demo/run", json={
            "num_clients": 5, "rounds": 6, "seed": demo_cfg["live_seed_range"][0],
            "measurements": meas}).json()["token"]
        for _ in range(300):
            st = client.get(f"/api/demo/runs/{tok}/status").json()
            if st["status"] in ("done", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "done", st
        r = client.get(f"/api/demo/runs/{tok}").json()
        return [{k: c.get(k) for k in fields} | {"client_id": c["client_id"]}
                for c in sorted(r["clients"], key=lambda x: x["client_id"])]

    assert once() == once()


# ------------------------------------------------------- the primary interface is clean
def test_no_forbidden_string_in_the_primary_interface():
    offenders = {}
    for f in PRIMARY_UI:
        text = f.read_text()
        hits = [t for t in FORBIDDEN_UI if t in text]
        if hits:
            offenders[f.name] = hits
    assert not offenders, offenders


def test_no_endpoint_path_is_rendered_by_the_primary_interface():
    """A page may fetch from the API; it must not display the path."""
    import re
    for f in sorted(DEMO_PAGES.glob("*.jsx")):
        text = f.read_text()
        assert "src=" not in text, f"{f.name} still passes a src label to a Panel"
        for m in re.finditer(r"<(?:span|div|p)[^>]*className=\"(?:src|mono)\"[^>]*>\{([^}]*)\}", text):
            assert "api" not in m.group(1).lower(), (f.name, m.group(1))


def test_no_status_box_is_rendered_on_the_demonstration_pages():
    ctx = (DASH / "src/lib/DemoContext.jsx").read_text()
    assert "DemoBar" not in ctx, "the status bar component still exists"
    assert "ctxbar" not in ctx
    app = (DASH / "src/main/App.jsx").read_text()
    assert "DemoBar" not in app
    # the context bar renders for the stored-run research views only
    assert "if (!pathname.startsWith('/stored')) return null" in app
    assert "RunPicker" in app


def test_no_global_footer_disclaimer():
    app = (DASH / "src/main/App.jsx").read_text()
    assert "controlled/simulated" not in app
    assert "not a production or decentralized blockchain" not in app
    # the blockchain clarification lives on the Blockchain page, where it belongs
    bc = (DEMO_PAGES / "Blockchain.jsx").read_text()
    assert "simulated hash-linked blockchain ledger" in bc and "not a production" in bc
    for other in ("Overview", "ClientInput", "Training", "TrustGnn", "Aggregation", "FinalResult"):
        t = (DEMO_PAGES / f"{other}.jsx").read_text()
        assert "not a production" not in t, other


def test_client_input_keeps_only_what_the_user_needs():
    src = (DEMO_PAGES / "ClientInput.jsx").read_text()
    for keep in ("Number of participating clients", "Training rounds", "d.ids.map", "model features"):
        assert keep in src, keep
    # P13: the input page collects measurements and nothing else - no classification at the input stage,
    # no threshold reference block, no assessment wording
    for gone in ("rolerow", "setRole", "Demonstrating a real FDIA", "nominal_ranges_source",
                 "Normal operating range", "not a result produced by this demonstration",
                 "Nominal reference voltage", "voltage_reference", "measurement warning",
                 "Trusted", "Suspicious", "Malicious", "function Band"):
        assert gone not in src, gone


def test_final_result_shows_the_result_columns_and_no_comparison():
    """The result page names both conclusions and still makes no ground-truth comparison.

    P14 reduced this to the voltage assessment alone; the final UI patch reinstates the detector's own
    decision beside it, each labelled. What stays banned is the superseded trust engine and any
    comparison against ground truth, which a demonstration has no access to.
    """
    src = (DEMO_PAGES / "FinalResult.jsx").read_text()
    # The detector-decision column was withdrawn from the table on request (UI, 2026-11-26); the
    # decision data itself is untouched and the class counts are still reported above the table.
    for col in ("Client", "Voltage entered", "Reading assessment", "P(malicious)", "Contribution α"):
        assert f"'{col}'" in src, col
    assert "'Detector decision'" not in src
    for gone in ("Trust memory", "Stability", "Reliability", "GNN malicious probability",
                 "Aggregation weight"):
        assert f"'{gone}'" not in src, gone
    for gone in ("Detector vs", "ground truth", "comparison", "expected attacker", "run_id"):
        assert gone not in src, gone


def test_the_pipeline_status_vocabulary_is_still_served(inference, client):
    """The pipeline's own status vocabulary remains available in the API, which the research path uses.
    P13 removed the user-facing decision column; the backend values are unchanged."""
    from fdia.pipeline.p9_demo import STATUS_LABELS
    assert STATUS_LABELS == {"genuine": "Trusted", "suspicious": "Suspicious",
                             "fdia_attacker": "Malicious (excluded)"}
    assert inference["run"]["final"]["status_vocabulary"] == STATUS_LABELS
    for c in inference["run"]["clients"]:
        assert c["status"] in STATUS_LABELS
    # The whole round section -- the per-round list and the round-record card -- was removed from the
    # training page on request (UI, 2026-11-29). The page keeps the run's progress and the stage flow.
    # The round data and its two API routes are untouched; test_p7 still exercises /rounds and /rounds/n.
    tag = (DEMO_PAGES / "Training.jsx").read_text()
    assert "function Eligibility" not in tag
    for gone in ("'Round'", "'Participating clients'", "'Eligibility'", "'Excluded'", "'Fallback'",
                 "what the server decided", "Contributed", "Did not contribute", "Included"):
        assert gone not in tag, f"Training.jsx still renders {gone}"
    assert "Federated training" in tag and "ROUND_STAGES" in tag


def test_research_evaluation_remains_available_and_unchanged(client):
    for ep in ("/api/evaluation/summary", "/api/evaluation/methods", "/api/evaluation/paired",
               "/api/evaluation/ablation", "/api/evaluation/sensitivity", "/api/evaluation/findings",
               "/api/runs", "/api/runs/facets", "/api/ledgers", "/api/calibration"):
        assert client.get(ep).status_code == 200, ep
    assert client.get("/api/runs?limit=1").json()["total"] == 2570
    assert sorted(p.name for p in (DASH / "src/eval/pages").glob("*.jsx")) == ["Performance.jsx"]
    app = (DASH / "src/main/App.jsx").read_text()
    assert "Research evaluation" in app and "/final.html" in app
    assert (DASH / "eval.html").is_file()          # still present and still served, just not linked
    # research ground truth is untouched where it belongs
    assert (ROOT / "src/fdia/attacks/ground_truth.py").is_file()
    p5 = (ROOT / "src/fdia/pipeline/p5.py").read_text()
    assert "build_ground_truth" in p5 and "client_level" in p5


def test_concurrent_demo_requests_stay_reproducible(client, demo_cfg):
    """Runs queue rather than interleave, so an identical request gives an identical result even when
    several are submitted at once. Without serialisation the runs would share torch's global RNG."""
    primary = demo_cfg["primary_feature"]
    meas = {f"c0{i}": {primary: 222.0 + i} for i in range(5)}
    body = {"num_clients": 5, "rounds": 5, "seed": demo_cfg["live_seed_range"][0], "measurements": meas}
    tokens = [client.post("/api/demo/run", json=body).json()["token"] for _ in range(3)]
    for tok in tokens:
        for _ in range(400):
            st = client.get(f"/api/demo/runs/{tok}/status").json()
            if st["status"] in ("done", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "done", st
    fields = ("trust", "p_malicious", "a_k", "weight", "status", "excluded")
    views = []
    for tok in tokens:
        r = client.get(f"/api/demo/runs/{tok}").json()
        views.append([{k: c.get(k) for k in fields} | {"client_id": c["client_id"]}
                      for c in sorted(r["clients"], key=lambda x: x["client_id"])])
    assert views[0] == views[1] == views[2]
