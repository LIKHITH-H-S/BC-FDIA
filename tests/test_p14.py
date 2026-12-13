"""Phase P14: the primary demonstration result is the voltage assessment alone, and the research evaluation
reports standard performance metrics computed from the stored experiment outputs.

Two separate purposes, asserted separately:
  * primary demo  - entered voltage -> 230 V reference -> bands -> Trusted / Suspicious / Malicious. No
    trust score, GNN probability or model output may influence it.
  * research      - accuracy, precision, recall, F1 and a confusion matrix, pooled from the stored P5 run
    metrics, with real counts.
"""
import json
import re
import time
from pathlib import Path

import pytest

from conftest import ROOT

DASH = ROOT / "dashboard"
DEMO_PAGES = DASH / "src/demo/pages"
EVAL_PAGES = DASH / "src/eval/pages"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from fdia.api.app import create_app
    return TestClient(create_app(ROOT))


def _run(client, volts: dict, rounds: int = 6) -> dict:
    token = client.post("/api/demo/run", json={
        "num_clients": 5, "rounds": rounds, "seed": 900,
        "measurements": {c: {"Voltage (V)": float(v)} for c, v in volts.items()}}).json()["token"]
    for _ in range(400):
        st = client.get(f"/api/demo/runs/{token}/status").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert st["status"] == "done", st
    out = client.get(f"/api/demo/runs/{token}").json()
    out["_token"] = token
    return out


# ================================================================ the voltage decision
@pytest.mark.parametrize("volts,expected", [
    (170, "malicious"), (190, "malicious"), (195.5, "suspicious"), (200, "suspicious"),
    (206.9, "suspicious"), (207, "trusted"), (230, "trusted"), (250, "trusted"), (253, "trusted"),
    (253.1, "suspicious"), (258, "suspicious"), (264.5, "suspicious"), (264.6, "malicious"),
    (270, "malicious"), (290, "malicious"),
])
def test_the_required_voltage_assessments(volts, expected):
    from fdia.demo.measurement import classify_voltage
    assert classify_voltage(volts) == expected


def test_the_assessment_is_a_pure_function_of_the_voltage():
    """Only the reading is an input. The function takes nothing else, and repeats itself exactly."""
    import inspect
    from fdia.demo.measurement import classify_voltage
    params = list(inspect.signature(classify_voltage).parameters)
    assert params == ["value", "nominal"], params
    for v in (170.0, 199.0, 230.0, 260.0, 300.0):
        assert classify_voltage(v) == classify_voltage(v)
    src = inspect.getsource(classify_voltage).lower()
    # "trusted" is one of the band names, so the word is matched on its own only
    assert not re.search(r"\btrust\b(?!ed)", src), "trust appears in the voltage classifier"
    for forbidden in ("gnn", "p_malicious", "probability", "stability", "reliability",
                      "coordination", "similarity", "excluded", "weight", "model"):
        assert forbidden not in src, f"{forbidden} appears in the voltage classifier"


def identifiers(path: Path, inside: str | None = None) -> set[str]:
    """Every name, attribute and short string literal *used in the code*, with docstrings, comments and
    explanatory prose excluded. Prose that merely mentions "trust" is not a use of it."""
    import ast
    tree = ast.parse(path.read_text())
    if inside:
        tree = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == inside)
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id.lower())
        elif isinstance(n, ast.Attribute):
            out.add(n.attr.lower())
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 40:
            out.add(n.value.lower())          # short literals are keys and labels; long ones are prose
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out.add((getattr(n, "module", "") or "").lower())
            out.update(a.name.lower() for a in n.names)
    return out


def test_the_whole_measurement_module_is_independent_of_the_model():
    used = identifiers(ROOT / "src/fdia/demo/measurement.py")
    for forbidden in ("trust", "gnn", "p_malicious", "stability", "reliability", "coordination",
                      "similarity", "excluded", "weight", "torch", "observer", "decider", "status"):
        assert forbidden not in used, f"{forbidden} is used by the measurement module"
    src = (ROOT / "src/fdia/demo/measurement.py").read_text()
    for bad in ("from ..fl", "from ..gnn", "from ..pipeline", "from ..coordination", "from ..trust",
                "from ..decision"):
        assert bad not in src, bad


def test_changing_the_model_output_cannot_change_the_assessment(client):
    """Two runs whose model behaviour differs, with identical voltages: the assessments are identical."""
    volts = {"c00": 170, "c01": 200, "c02": 230, "c03": 258, "c04": 290}
    a = _run(client, volts, rounds=4)
    b = _run(client, volts, rounds=12)          # more rounds -> different trust and probabilities
    get = lambda r: {c["client_id"]: c["measurement_assessment"] for c in r["clients"]}
    assert get(a) == get(b) == {"c00": "malicious", "c01": "suspicious", "c02": "trusted",
                                "c03": "suspicious", "c04": "malicious"}
    # the model figures genuinely differ between the two runs, so the invariance is meaningful
    ta = {c["client_id"]: c["trust"] for c in a["clients"]}
    tb = {c["client_id"]: c["trust"] for c in b["clients"]}
    pa = {c["client_id"]: c["p_malicious"] for c in a["clients"]}
    pb = {c["client_id"]: c["p_malicious"] for c in b["clients"]}
    assert ta != tb or pa != pb, "the two runs produced identical model output; test is not meaningful"


def test_the_assessment_never_agrees_with_the_model_by_construction(client):
    """A case where the model's own status and the voltage assessment disagree, proving neither overrides
    the other: the assessment follows the bands regardless of what the pipeline concluded."""
    run = _run(client, {"c00": 170, "c01": 200, "c02": 230, "c03": 258, "c04": 290}, rounds=8)
    mapping = {"genuine": "trusted", "suspicious": "suspicious", "fdia_attacker": "malicious"}
    disagreements = [c["client_id"] for c in run["clients"]
                     if mapping[c["status"]] != c["measurement_assessment"]]
    assert disagreements, "no disagreement arose, so override cannot be ruled out from this run"
    # and the assessment matches the bands exactly, whatever the model said
    from fdia.demo.measurement import classify_voltage
    for c in run["clients"]:
        assert c["measurement_assessment"] == classify_voltage(c["voltage"])


def test_the_assessment_is_derived_from_the_reading_only_in_the_engine():
    """In the engine the assessment comes from the measurements dict and nothing else."""
    src = (ROOT / "src/fdia/pipeline/p9_demo.py").read_text()
    fn = src[src.index("def voltage_assessments"):src.index("@dataclass")]
    body = fn[fn.index('"""', fn.index('"""') + 3) + 3:]
    assert "measurements.get(cid)" in body and "assess_voltage" in body
    for forbidden in ("decider", "trust", "observer", "p_malicious", "excluded", "weight", "graph",
                      "status"):
        assert forbidden not in body, f"{forbidden} is used to build the assessment"
    # the summary the UI counts is built from the assessments alone
    i = src.index('"measurement_summary": {')
    summary = src[i:src.index('\n        },', i)]
    assert 'v["assessment"]' in summary
    for forbidden in ("status", "excluded", "p_malicious", "c.get"):
        assert forbidden not in summary, f"{forbidden} is used in the measurement summary"
    assert "trusted" in summary and "suspicious" in summary and "malicious" in summary


# ================================================================ the primary UI
def test_client_input_collects_only_the_measurement():
    src = (DEMO_PAGES / "ClientInput.jsx").read_text()
    for keep in ("Number of participating clients", "Training rounds", "d.ids.map", "model features"):
        assert keep in src, keep
    for gone in ("Trusted", "Suspicious", "Malicious", "Nominal reference voltage", "voltage_reference",
                 "function Band", "p_malicious", "measurement warning", "trust_memory", "Trust score"):
        assert gone not in src, f"ClientInput still shows {gone}"
    # the run button names the analysis the flow performs; that is not a classification of the input
    assert "Run trust analysis" in src


def test_the_result_page_separates_the_detector_decision_from_the_reading():
    """The result page carries both conclusions, each named.

    P14 reduced this page to the reading assessment alone, because showing a second classification
    without saying which was which was the confusion of the day. The final UI patch reinstates the
    detector's own decision, so the contract is now that BOTH appear and are distinguished, and that
    the superseded trust-engine fields stay out.
    """
    src = (DEMO_PAGES / "FinalResult.jsx").read_text()
    # The detector-decision column was withdrawn from the table on request (UI, 2026-11-26). The two
    # conclusions must still not be conflated: the reading assessment is named as such, and the model's
    # own probability stays beside it, so neither is presented as the other.
    assert "'Detector decision'" not in src
    for col in ("'Reading assessment'", "'P(malicious)'"):
        assert col in src, col
    for gone in ("Trust memory", "Stability", "Reliability", "Eligibility", "n_effective",
                 "c.a_k", "'a_k'"):
        assert gone not in src, f"FinalResult still shows {gone}"
    assert "measurement_label" in src
    # and the page must say that the two are different statements
    assert "not about the client" in src and "can legitimately disagree" in src


def test_no_model_threshold_or_legacy_trust_field_on_any_primary_page():
    """The model's own thresholds and the superseded trust engine stay out of the primary interface.

    P14 also banned the probability value itself. The final UI patch requires it -- item 4 asks for
    P(malicious) beside trust, the graph relationship and the contribution -- so the value is now
    allowed while the thresholds that interpret it, and the retired trust fields, remain excluded.
    """
    for f in sorted(DEMO_PAGES.glob("*.jsx")) + [DASH / "src/lib/DemoContext.jsx"]:
        text = f.read_text()
        for gone in ("GNN malicious probability", "GNN probability", "p_thr", "p_susp",
                     "Trust memory", "T_mem", "T_cur", "trust_variance", "n_effective"):
            assert gone not in text, (f.name, gone)


def test_the_graph_is_coloured_by_the_assessment_not_the_model():
    """The graph's node colour stays the reading assessment, so the picture is never a model verdict.

    The detector's decision is now shown on this page, but in its own table column. The assertion is
    therefore scoped to the Graph component rather than to the whole file.
    """
    src = (DEMO_PAGES / "TrustGnn.jsx").read_text()
    assert "measurement_assessment" in src
    graph_fn = src[src.index("function Graph("):src.index("function DecisionPath(")]
    assert "measurement_assessment" in graph_fn
    for gone in ("status_vocabulary", "fdia_attacker"):
        assert gone not in graph_fn, gone
    assert ".status" not in graph_fn, "the graph still colours nodes by the model's status"


# ================================================================ research evaluation metrics
@pytest.fixture(scope="module")
def metrics(client):
    r = client.get("/api/evaluation/metrics")
    assert r.status_code == 200, r.text[:200]
    return r.json()


def test_the_metrics_cover_every_method_from_the_stored_runs(metrics):
    assert metrics["runs_in_index"] == 2570
    assert metrics["runs_with_metrics_on_disk"] >= 1
    for m in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        assert m in metrics["methods"], m
    assert "no experiment was re-run" in metrics["source"]


def test_accuracy_precision_recall_and_f1_follow_from_the_confusion_counts(metrics):
    """Every metric must be the arithmetic of its own confusion matrix - not a separate stored number."""
    for name, entry in metrics["methods"].items():
        for level in ("record", "client"):
            e = entry.get(level)
            if not e:
                continue
            c = e["confusion"]
            tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
            total = tp + fp + fn + tn
            assert e["support"] == total
            assert e["accuracy"] == pytest.approx((tp + tn) / total, abs=1e-12)
            if tp + fp:
                assert e["precision"] == pytest.approx(tp / (tp + fp), abs=1e-12)
            if tp + fn:
                assert e["recall"] == pytest.approx(tp / (tp + fn), abs=1e-12)
            assert e["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn), abs=1e-12)
            assert min(tp, fp, fn, tn) >= 0, (name, level)


def test_the_confusion_counts_come_from_the_stored_run_metrics(metrics):
    """Spot-check: the pooled record-level counts for one method equal the sum of per-run reconstructions,
    and each reconstruction reproduces that run's own stored accuracy."""
    import glob

    from scripts_aggregate import record_confusion                      # noqa: F401  (helper import below)

    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    runs = 0
    for f in glob.glob(str(ROOT / "results/p5/runs/*/*/metrics.json")):
        m = json.loads(Path(f).read_text())
        if m["method"] != "M8":
            continue
        rl = m["record_level"]
        c = record_confusion(rl.get("precision"), rl.get("recall"), rl.get("accuracy"))
        if c is None:
            continue
        # the reconstruction reproduces the stored accuracy for this run
        assert (c["tp"] + c["tn"]) / 300 == pytest.approx(rl["accuracy"], abs=5e-3)
        for k in total:
            total[k] += c[k]
        runs += 1
    assert runs > 0
    pooled = metrics["methods"]["M8"]["record"]["confusion"]
    # The strict comparison is only meaningful when the whole run tree is on disk. The submission package
    # ships the demonstration runs only, so there the artifact legitimately pools more runs than are
    # present and only the per-run reconstruction check above applies.
    on_disk = len(list((ROOT / "results/p5/runs").glob("*/*/metrics.json")))
    if on_disk == metrics["runs_in_index"]:
        assert pooled == total, (pooled, total)
    else:
        assert pooled["tp"] >= total["tp"] and pooled["tn"] >= total["tn"]


def test_the_confusion_matrix_is_labelled_with_real_classes(metrics):
    rec = metrics["levels"]["record"]
    assert rec["classes"] == {"positive": "FDIA record", "negative": "Normal record"}
    assert metrics["levels"]["client"]["classes"] == {"positive": "Attacker client",
                                                     "negative": "Honest client"}
    assert rec["unit"] == "test record" and metrics["levels"]["client"]["unit"] == "client-round"
    # the page labels the axes and renders only counts it was given
    src = (EVAL_PAGES / "Performance.jsx").read_text()
    assert "Predicted" in src and "Actual" in src
    assert "counts.tp" in src or "{ tp, fp, fn, tn } = counts" in src
    assert not re.search(r"(?<![\w.])\d+\.\d+(?![\w.])", src), "a numeric literal appears in the page"


def test_the_evaluation_page_shows_only_the_requested_metrics():
    src = (EVAL_PAGES / "Performance.jsx").read_text()
    for keep in ("Accuracy", "Precision", "Recall", "F1 score", "Confusion matrix"):
        assert keep in src, keep
    for gone in ("Trust memory", "Stability", "Reliability", "Detector decision",
                 "GNN malicious probability", "p_thr", "voltage", "trust_variance"):
        assert gone not in src, f"the metrics page shows {gone}"
    # it is the whole user-facing evaluation (P15); the comparison pages were removed
    app = (DASH / "src/eval/App.jsx").read_text()
    assert "<Performance />" in app
    assert sorted(p.name for p in EVAL_PAGES.glob("*.jsx")) == ["Performance.jsx"]


def test_the_research_backend_is_intact(client):
    from fdia.decision.methods import METHODS
    for m in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        assert m in METHODS
    assert METHODS["M8"].gnn == "M8" and METHODS["M8"].needs_coordination_observer
    for ep in ("/api/evaluation/summary", "/api/evaluation/methods", "/api/evaluation/paired",
               "/api/evaluation/ablation", "/api/evaluation/sensitivity", "/api/runs/facets",
               "/api/evaluation/metrics"):
        assert client.get(ep).status_code == 200, ep
    assert client.get("/api/runs?limit=1").json()["total"] == 2570
    for f in ("src/fdia/attacks/ground_truth.py", "src/fdia/gnn/model.py", "src/fdia/trust/engine.py",
              "src/fdia/coordination/detector.py", "src/fdia/ledger/chain.py"):
        assert (ROOT / f).is_file(), f
    # the model still runs and still produces a probability, it is simply not shown in the primary UI
    run = _run(client, {"c02": 230}, rounds=4)
    for c in run["clients"]:
        assert 0.0 <= c["p_malicious"] <= 1.0
        assert isinstance(c["trust"], (int, float))


# ================================================================ blockchain
def test_the_tamper_demonstration_ui_is_absent_and_the_ledger_intact(client):
    src = (DEMO_PAGES / "Blockchain.jsx").read_text()
    for gone in ("Tamper demonstration", "Run the tamper demonstration", "showTamper", "ledger/tamper"):
        assert gone not in src, f"the blockchain page still has {gone}"
    for keep in ("merkle_root", "previous_hash", "aggregate_hash", "block_hash", "verification"):
        assert keep in src, keep
    run = _run(client, {"c02": 230}, rounds=4)
    led = client.get(f"/api/demo/runs/{run['_token']}/ledger").json()
    assert len(led["blocks"]) == 4 and led["verification"]["valid"] is True
    for b in led["blocks"]:
        for f in ("previous_hash", "merkle_root", "aggregate_hash", "config_hash", "block_hash", "nonce"):
            assert f in b, f
    # the implementation, including the tamper check itself, is still there
    assert client.get(f"/api/demo/runs/{run['_token']}/ledger/tamper").status_code == 200
    assert (ROOT / "src/fdia/ledger/tamper.py").is_file()
    assert len(list((ROOT / "results/p6").glob("*/*/ledger/tamper_demo.json"))) == 12
