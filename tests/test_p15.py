"""Phase P15: the research evaluation presents one model - the combined proposed model - and its performance.

The per-method progression M1 -> M8, the comparison tables, the research findings, the scenario, partition,
scale, shifted, ablation and sensitivity analyses, the GNN curves and the exports are gone from the
user-facing evaluation. The stored artifacts, the evaluation API and the research implementation are intact.
"""
import json
import re
from pathlib import Path

import pytest

from conftest import ROOT

DASH = ROOT / "dashboard"
EVAL = DASH / "src/eval"
EVAL_PAGES = EVAL / "pages"
REMOVED_SECTIONS = ["Method comparison", "M1–M8 comparison", "Research findings", "Comparative findings",
                    "Ablation", "Sensitivity", "Scenario analysis", "IID vs non-IID", "Shifted test",
                    "GNN ROC / PR", "Exports", "K = 5 / 10 / 20", "All methods"]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from fdia.api.app import create_app
    return TestClient(create_app(ROOT))


@pytest.fixture(scope="module")
def metrics(client):
    r = client.get("/api/evaluation/metrics")
    assert r.status_code == 200, r.text[:200]
    return r.json()


def eval_source() -> str:
    """The evaluation interface's code with line comments stripped. A comment explaining what was removed
    is not a rendered section, and `export default` is a JavaScript keyword rather than an export button."""
    import re as _re
    out = []
    for f in sorted(EVAL.rglob("*.jsx")):
        for line in f.read_text().splitlines():
            code = _re.sub(r"//.*$", "", line)
            code = _re.sub(r"^\s*export default\s+", "", code)
            out.append(code)
    return "\n".join(out)


# ---------------------------------------------------------------- 1. M1-M7 are not displayed
def test_no_individual_method_is_displayed():
    src = eval_source()
    for m in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
        assert not re.search(rf"\b{m}\b", src), f"{m} appears in the evaluation interface"
    # and no method identifier is rendered at all: the page names the combined model instead
    assert not re.search(r"\bM8\b", src), "an internal method identifier appears in the interface"
    assert "combined_model" in src and "combined?.label" in src


def test_the_combined_proposed_model_is_named_by_the_backend(metrics):
    cm = metrics["combined_model"]
    assert cm["label"] == "Combined Proposed Model"
    assert cm["key"] == "M8"
    assert cm["components"] == ["trust scoring", "coordination detection",
                                "GNN client classification", "trust-aware aggregation"]
    # the page reads the label and the key from the payload rather than spelling either itself
    src = (EVAL_PAGES / "Performance.jsx").read_text()
    assert "data.methods?.[combined?.key]" in src
    assert '"M8"' not in src and "'M8'" not in src


# ---------------------------------------------------------------- 2-3. the comparison sections are gone
def test_no_comparison_or_analysis_section_remains():
    src = eval_source()
    for section in REMOVED_SECTIONS:
        assert section not in src, f"the evaluation interface still contains {section}"
    for word in ("progression", "compares", "comparison", "paired", "wilcoxon", "leave-one-out"):
        assert word not in src.lower(), f"the evaluation interface still mentions {word}"


def test_only_the_performance_page_remains():
    pages = sorted(p.name for p in EVAL_PAGES.glob("*.jsx"))
    assert pages == ["Performance.jsx"], pages
    for gone in ("Methods.jsx", "Findings.jsx", "Scenarios.jsx", "Partitions.jsx", "Scale.jsx",
                 "Shifted.jsx", "Ablation.jsx", "Sensitivity.jsx", "GnnCurves.jsx", "Exports.jsx"):
        assert not (EVAL_PAGES / gone).exists(), gone


def test_no_export_control_or_download_remains():
    """No export or download affordance. `export` as a module keyword is not one, so the check looks for the
    things a user could click or receive."""
    src = eval_source()
    for gone in ("Export", "download", "Download", ".csv", "exportUrl", "Blob", "StreamingResponse",
                 "evaluation/export"):
        assert gone not in src, f"the evaluation interface still offers {gone}"
    assert "<button" not in src or "Export" not in src


def test_no_navigation_entries_for_removed_sections():
    app = (EVAL / "App.jsx").read_text()
    assert "NavLink" not in app and "PAGES" not in app and "<nav>" not in app
    assert "HashRouter" not in app and "Routes" not in app, "no routes remain to navigate between"
    # the one link that remains goes back to the main dashboard
    assert '/main.html' in app
    assert app.count("href=") == 1


def test_the_page_ends_after_model_performance():
    app = (EVAL / "App.jsx").read_text()
    main = app[app.index("<main>"):app.index("</main>")]
    assert main.count("<") - main.count("</") >= 0
    assert "<Performance />" in main
    # nothing is rendered after the performance component
    after = main[main.index("<Performance />") + len("<Performance />"):]
    assert not re.search(r"<[A-Za-z]", after), f"content remains after Model Performance: {after[:120]}"
    # and the old global footer note is gone
    assert "confidence intervals" not in app and "controlled/simulated" not in app


# ---------------------------------------------------------------- 4. only the five metrics
def test_model_performance_shows_only_the_five_metrics():
    src = (EVAL_PAGES / "Performance.jsx").read_text()
    for keep in ("Accuracy", "Precision", "Recall", "F1 score", "Confusion matrix"):
        assert keep in src, keep
    for gone in ("Trust", "Trust memory", "Stability", "Reliability", "GNN probability",
                 "Detector threshold", "Coordination score", "p_thr", "p_susp", "roc_auc", "pr_auc",
                 "mcc", "balanced_accuracy", "specificity", "voltage", "trust_variance"):
        assert gone not in src, f"the metrics page shows {gone}"
    # one evaluation level is presented: the project's primary question, FDIA record detection
    assert "FDIA record-level performance" in src
    for gone in ("Client level", "client level", "Attacker client", "Honest client", "entry.client",
                 "levels?.client", "levels.client"):
        assert gone not in src, f"the evaluation page still presents {gone}"


def test_the_record_level_keeps_its_real_class_labels(metrics):
    assert metrics["levels"]["record"]["classes"] == {"positive": "FDIA record",
                                                     "negative": "Normal record"}
    # the client level is no longer presented in the interface, and is deliberately still served: the
    # aggregation, the stored artifact and the API keep it, so only the presentation was narrowed
    assert metrics["levels"]["client"]["classes"] == {"positive": "Attacker client",
                                                     "negative": "Honest client"}
    src = (EVAL_PAGES / "Performance.jsx").read_text()
    assert "Predicted" in src and "Actual" in src
    # each cell of the matrix says which of the four counts it is
    for quadrant in ("'TN'", "'FP'", "'FN'", "'TP'"):
        assert quadrant in src, quadrant
    assert "classes?.positive" in src and "classes?.negative" in src


# ---------------------------------------------------------------- 5. the data is the real stored data
def test_the_metrics_come_from_the_stored_evaluation_data(metrics):
    entry = metrics["methods"][metrics["combined_model"]["key"]]
    assert entry["runs"]["record_runs"] > 0
    assert "no experiment was re-run" in metrics["source"]
    for level in ("record", "client"):
        e = entry[level]
        c = e["confusion"]
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        total = tp + fp + fn + tn
        assert total == e["support"] and min(tp, fp, fn, tn) >= 0
        # every displayed metric is the arithmetic of its own confusion matrix
        assert e["accuracy"] == pytest.approx((tp + tn) / total, abs=1e-12)
        assert e["precision"] == pytest.approx(tp / (tp + fp), abs=1e-12)
        assert e["recall"] == pytest.approx(tp / (tp + fn), abs=1e-12)
        assert e["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn), abs=1e-12)
    # the artifact it reads is derived from the stored runs, with the per-run check recorded
    art = json.loads((ROOT / "results/p14/evaluation_metrics.json").read_text())
    assert art["runs_in_index"] == 2570
    assert art["levels"]["record"]["runs_excluded_by_the_check"] == 0


def test_no_numeric_literal_is_written_into_the_evaluation_interface():
    for f in sorted(EVAL.rglob("*.jsx")):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            code = re.sub(r"//.*$", "", line)
            m = re.search(r"(?<![\w.])\d+\.\d+(?![\w.])", code)
            assert not m, f"{f.name}:{i} numeric literal {m.group(0)}"


# ---------------------------------------------------------------- 6. nothing underneath was deleted
def test_the_research_implementation_and_endpoints_are_intact(client):
    from fdia.decision.methods import METHODS
    for m in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        assert m in METHODS, f"{m} was removed from the implementation"
    assert any(m.startswith("M8-") for m in METHODS)
    for f in ("src/fdia/fl/runner.py", "src/fdia/trust/engine.py", "src/fdia/coordination/detector.py",
              "src/fdia/gnn/model.py", "src/fdia/fl/aggregation.py", "src/fdia/ledger/chain.py",
              "src/fdia/attacks/ground_truth.py", "src/fdia/pipeline/p5.py"):
        assert (ROOT / f).is_file(), f
    # every evaluation endpoint still serves, including the ones the removed pages used
    for ep in ("/api/evaluation/metrics", "/api/evaluation/summary", "/api/evaluation/methods",
               "/api/evaluation/paired", "/api/evaluation/ablation", "/api/evaluation/sensitivity",
               "/api/evaluation/findings", "/api/runs", "/api/runs/facets", "/api/ledgers"):
        assert client.get(ep).status_code == 200, ep
    assert client.get("/api/runs?limit=1").json()["total"] == 2570
    # the per-method analysis artifacts are untouched
    s = json.loads((ROOT / "results/p5/analysis/summary.json").read_text())
    assert len(s["method_summary"]) == 16


def test_the_primary_voltage_only_demo_is_unchanged():
    from fdia.demo.measurement import classify_voltage
    for v, expected in ((170, "malicious"), (200, "suspicious"), (230, "trusted"),
                        (258, "suspicious"), (290, "malicious")):
        assert classify_voltage(v) == expected
    # the primary pages carry no model THRESHOLD and no retired trust field. The probability value
    # itself is now shown, which the final UI patch requires; see test_p14 for that contract.
    for f in sorted((DASH / "src/demo/pages").glob("*.jsx")):
        text = f.read_text()
        for gone in ("GNN malicious probability", "Trust memory", "p_thr", "p_susp"):
            assert gone not in text, (f.name, gone)
    final_result = (DASH / "src/demo/pages/FinalResult.jsx").read_text()
    # the detector-decision column was withdrawn on request (UI, 2026-11-26); the reading assessment
    # and the probability value stay, so the page still shows the model's output without a threshold
    assert "'Detector decision'" not in final_result
    assert "'Reading assessment'" in final_result and "'P(malicious)'" in final_result


def test_the_frozen_artifacts_were_not_touched():
    """This phase changes interface files only; the baseline manifest must still verify.

    --complete demands the whole frozen tree on disk. The submission package ships a subset of it by
    design, so in an extracted package the verifier runs in present-only mode; the requirement there is
    unchanged in substance, every shipped frozen artifact must still be byte-identical to the baseline,
    and nothing may have been added inside a frozen path.
    """
    import subprocess
    import sys
    man = json.loads((ROOT / "results/p8/frozen_manifest.json").read_text())
    complete = all((ROOT / k).is_file() for k in man["files"])
    out = ROOT / "results/p8/_test_p15_frozen.json"
    r = subprocess.run([sys.executable, "scripts/verify_frozen.py", *(["--complete"] if complete else []),
                        "--json", str(out.relative_to(ROOT))], cwd=ROOT, capture_output=True, text=True,
                       env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})
    try:
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-800:]
        doc = json.loads(out.read_text())
        assert doc["verdict"] == "OK" and doc["files_changed"] == []
        assert doc["files_added_inside_a_frozen_path"] == []
        assert doc["files_verified_identical"] == doc["files_present"] > 0
        assert doc["manifest_files"] == 18945
        if complete:
            assert doc["files_present"] == doc["manifest_files"] == 18945
    finally:
        out.unlink(missing_ok=True)
