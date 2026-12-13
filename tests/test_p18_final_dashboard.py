"""The final research dashboard: its provenance boundary, its arithmetic and its honesty.

These tests do not re-derive the research findings. They guard the properties that would make the final
surface misleading: a value arriving from the superseded experiment, a metric that disagrees with its own
stored confusion counts, an attacker-majority configuration reaching a primary figure, an undefined
statistic rendered as a zero, a claim the evidence does not support, or a ledger implied where none exists.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = ROOT / "dashboard/src/final"
PAYLOAD = ROOT / "results/p17/dashboard/final_evidence.json"
MATRIX = ROOT / "results/p17/matrix"
METHODS = ("centralized", "fedavg", "fedavg_trust", "proposed")

pytestmark = pytest.mark.skipif(not PAYLOAD.exists(),
                                reason="the final evidence payload has not been generated")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from fdia.api.app import create_app
    return TestClient(create_app(ROOT))


@pytest.fixture(scope="module")
def payload(client) -> dict:
    r = client.get("/api/evaluation/final")
    assert r.status_code == 200
    return r.json()


@pytest.fixture(scope="module")
def sources() -> dict[Path, str]:
    return {p: p.read_text() for p in sorted(FINAL_DIR.rglob("*"))
            if p.suffix in (".js", ".jsx")}


# --------------------------------------------------------------------------- provenance boundary
def test_the_final_surface_reads_only_the_two_final_routes(sources):
    """Every API path constructed anywhere under src/final must be one of the two final routes."""
    allowed = {"/api/evaluation/final", "/api/evaluation/final/run"}
    found = set()
    for path, text in sources.items():
        for m in re.finditer(r"['\"`](/api/[^'\"`]*)['\"`]", text):
            found.add((path.name, m.group(1)))
    assert found, "no API path was found under src/final"
    offenders = sorted(f"{n}: {p}" for n, p in found if p not in allowed)
    assert not offenders, offenders


def test_only_the_adapter_constructs_an_api_path(sources):
    """Pages and components must go through src/final/lib/source.js, never fetch for themselves."""
    for path, text in sources.items():
        if path.name == "source.js":
            continue
        assert "/api/" not in text, f"{path.name} constructs an API path of its own"
        assert "useApi(" not in text, f"{path.name} calls useApi directly instead of the adapter"


def test_no_final_file_imports_an_obsolete_adapter(sources):
    """RunContext is the P5 run picker and DemoContext is the demonstration state; neither belongs here."""
    for path, text in sources.items():
        for banned in ("RunContext", "DemoContext", "exportUrl"):
            assert banned not in text, f"{path.name} imports {banned}"


def test_no_superseded_identifier_appears_in_the_final_source(sources):
    """A value from the earlier architecture must not be nameable, let alone reachable."""
    banned = ("evaluation/metrics", "evaluation/summary", "evaluation/paired", "evaluation/ablation",
              "evaluation/sensitivity", "evaluation/scenarios", "evaluation/partitions",
              "evaluation/scale", "evaluation/shifted", "evaluation/coordination",
              "evaluation/findings", "T_mem", "T_cur", "n_effective", "coord_", "p5_runs")
    for path, text in sources.items():
        for b in banned:
            assert b not in text, f"{path.name} references {b}"
    # The M-ladder must not be READ: no file may index or access an M1-M8 key. Naming the ladder in a
    # comment, or in the label of the link out to the historical surface, is the provenance boundary
    # being stated rather than crossed, so only accessors are forbidden.
    accessor = re.compile(r"""(\[\s*['"]M[1-8]['"]\s*\]|\.M[1-8]\b|['"]M[1-8]['"]\s*:)""")
    for path, text in sources.items():
        for i, line in enumerate(text.splitlines(), 1):
            code = re.sub(r"//.*$", "", line)
            m = accessor.search(code)
            if m:
                pytest.fail(f"{path.name}:{i} reads a superseded method key: {m.group(0)}")


def test_the_payload_carries_no_superseded_value(payload):
    """The exclusion statement is allowed to name what is excluded; nothing else may.

    `provenance.excludes` exists to say in words that no superseded value contributed, so it is the
    one field where those names legitimately appear. Every other field is checked.
    """
    excludes = payload["provenance"]["excludes"]
    assert "no value in this payload comes from P5" in excludes
    rest = dict(payload)
    rest["provenance"] = {k: v for k, v in payload["provenance"].items() if k != "excludes"}
    text = json.dumps(rest)
    for banned in ("results/p5", "results/p14", "results/p4/gnn", "T_mem", "n_effective",
                   "coord_group", "12-feature", "M1-M8"):
        assert banned not in text, banned


def test_every_source_artifact_named_by_the_payload_is_within_the_boundary(payload):
    """Three sources are permitted, and no result artifact outside P17 is.

    The frozen P17 experiment and its analysis supply every metric; the aggregation script is named
    as the generator; and `config/scenarios/*.yaml` supplies the scenario definitions, which is the
    source `matrix_config.json`'s own scenario_mapping already records. Nothing else may appear, and
    in particular no superseded result tree.
    """
    allowed = ("results/p17/", "scripts/", "config/scenarios/")
    for a in payload["provenance"]["source_artifacts"]:
        assert a.startswith(allowed), a
        assert "results/p5" not in a and "results/p14" not in a, a
    # the scenario definitions must each cite their own preset, and nothing else
    for name, s in payload["scenario_definitions"].items():
        assert s["source"] == f"config/scenarios/{name}.yaml", s


def test_the_scenario_definitions_come_from_the_frozen_presets(payload):
    """Each description is a verbatim slice of its preset's own comment, not text written for the UI."""
    assert sorted(payload["scenario_definitions"]) == [
        "A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy"]
    for name, s in payload["scenario_definitions"].items():
        preset = (ROOT / f"config/scenarios/{name}.yaml").read_text()
        comment = next(ln.lstrip("# ").rstrip() for ln in preset.splitlines()
                       if ln.lstrip().startswith("#"))
        assert s["source_comment"] == comment, name
        assert s["description"] in comment, name
        assert s["description"] == comment.split("[")[0].strip().rstrip("."), name
        # the attack configuration must be the one the experiment itself resolves
        from fdia.pipeline.p17_matrix import canonical_attack
        a = canonical_attack(ROOT, name).model_dump(mode="json")
        for k, v in s["attack"].items():
            assert a[k] == v, (name, k)


def test_the_robustness_page_renders_the_definitions_from_the_payload(sources):
    page = sources[FINAL_DIR / "pages/Robustness.jsx"]
    assert "scenario_definitions" in page
    assert "not a description written for this page" in page
    # the swept scenarios' fraction comes from the sweep, not from a preset default
    assert "comes from the sweep above" in page
    # no scenario description may be typed into the page
    for phrase in ("single malicious client", "coordinated group", "on-off attackers",
                   "within-range"):
        assert phrase not in page, phrase


def test_the_final_sidebar_carries_no_internal_method_identifier(sources):
    """No method identifier, and no entry point into the superseded evaluation.

    The link to the historical evaluation was withdrawn from this sidebar so an examiner cannot enter
    the superseded surface by accident. The live demonstration stays linked: it runs the finalized
    architecture. Neither eval.html nor Performance.jsx nor the P14 artifacts are deleted.
    """
    app = sources[FINAL_DIR / "App.jsx"]
    shell = app[app.index("<aside"):app.index("</aside>")]
    assert not re.search(r"\bM[1-8]\b", shell), shell
    assert "/eval.html" not in shell
    assert "Historical" not in shell
    assert "/main.html" in shell


def test_the_limitations_card_adds_no_claim_of_its_own(sources):
    page = sources[FINAL_DIR / "pages/FinalEvidence.jsx"]
    card = page[page.index('title="Limitations"'):]
    assert "already shown elsewhere on this dashboard" in card
    # every figure in the card is read from the payload, never typed
    assert not re.search(r"\b0\.\d{3,}\b", card), re.findall(r"\b0\.\d{3,}\b", card)
    for boundary in ("versus_centralized", "detection_bundle", "ledger", "gnn"):
        assert f"claim_boundaries.{boundary}" in card, boundary
    assert "hypothesis, not a tested mechanism" in card


# --------------------------------------------------------------------------- shape and counts
def test_the_payload_describes_the_frozen_experiment(payload):
    p = payload["provenance"]
    assert payload["schema"] == "fdia-p17-final-dashboard-v1"
    assert (p["configurations"], p["method_runs"]) == (312, 1248)
    assert (p["primary_configurations"], p["degenerate_configurations"]) == (276, 36)
    assert p["seeds"] == [100, 101, 102]
    assert p["primary_scope"] == "balanced"
    assert p["protocol_identical_across_runs"] is True
    assert len(payload["configurations"]) == 312
    assert payload["overall"]["configurations"] == 276


def test_the_configuration_list_matches_the_stored_runs(payload):
    on_disk = {p.stem for p in (MATRIX / "runs").glob("*.json")}
    listed = {c["experiment_id"] for c in payload["configurations"]}
    assert listed == on_disk
    degenerate = {c["experiment_id"] for c in payload["configurations"]
                  if c["degenerate_configuration"]}
    assert len(degenerate) == 36
    assert set(payload["provenance"]["degenerate_experiment_ids"]) == degenerate


def test_the_degeneracy_rule_is_re_derivable(payload):
    """Re-derived from the stored runs. The payload carries the flag, not a second copy of the counts."""
    flag = {c["experiment_id"]: c["degenerate_configuration"] for c in payload["configurations"]}
    assert len(flag) == 312
    for p in sorted((MATRIX / "runs").glob("*.json")):
        d = json.loads(p.read_text())
        want = d["attacker_count"] > d["client_count"] / 2
        assert flag[d["experiment_id"]] == want == (d["degenerate_configuration"] is True), p.stem
    assert sum(flag.values()) == 36


# --------------------------------------------------------------------------- arithmetic
def test_every_pooled_metric_reconciles_with_its_own_confusion_counts(payload):
    for m in METHODS:
        p = payload["overall"]["pooled_counts"][m]
        c = p["pooled_confusion_counts"]
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        total = tp + fp + fn + tn
        assert total == 276 * 300, (m, total)
        assert p["micro_accuracy"] == pytest.approx((tp + tn) / total, abs=1e-12)
        assert p["micro_precision"] == pytest.approx(tp / (tp + fp), abs=1e-12)
        assert p["micro_recall"] == pytest.approx(tp / (tp + fn), abs=1e-12)
        prec, rec = p["micro_precision"], p["micro_recall"]
        assert p["micro_f1"] == pytest.approx(2 * prec * rec / (prec + rec), abs=1e-12)


def test_the_pooled_counts_equal_the_sum_of_the_stored_counts(payload):
    """The payload's counts must be the artifacts' counts, not a reconstruction from ratios."""
    want = {m: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for m in METHODS}
    for p in sorted((MATRIX / "runs").glob("*.json")):
        doc = json.loads(p.read_text())
        if doc.get("degenerate_configuration") is True:
            continue
        for m in METHODS:
            for k, v in doc["methods"][m]["test"]["scopes"]["balanced"]["confusion"].items():
                want[m][k] += int(v)
    for m in METHODS:
        assert payload["overall"]["pooled_counts"][m]["pooled_confusion_counts"] == want[m], m


def test_the_displayed_means_equal_the_stored_per_configuration_values(payload):
    import numpy as np
    runs = [json.loads(p.read_text()) for p in sorted((MATRIX / "runs").glob("*.json"))]
    primary = [r for r in runs if r.get("degenerate_configuration") is not True]
    for m in METHODS:
        for k in ("accuracy", "precision", "recall", "f1"):
            vals = [r["methods"][m]["test"]["scopes"]["balanced"][k] for r in primary]
            assert payload["overall"]["methods"][m][k]["mean"] == pytest.approx(
                float(np.mean(vals)), abs=1e-12), (m, k)


def test_the_ablation_steps_sum_to_the_total(payload):
    t = payload["ablation"]["steps"]["decomposition_of_the_total"]
    assert t["sums_exactly"] is True
    assert (t["attributable_to_step_1_voltage_trust"]
            + t["attributable_to_step_2_detection_bundle"]) == pytest.approx(
        t["proposed_minus_fedavg_f1"], abs=1e-12)
    assert t["share_step_1_pct"] + t["share_step_2_pct"] == pytest.approx(100.0, abs=1e-9)


def test_the_ablation_contains_exactly_two_steps(payload):
    steps = payload["ablation"]["steps"]
    named = [k for k in steps if k.startswith("step_")]
    assert sorted(named) == ["step_1_voltage_trust", "step_2_detection_subsystem"]


# --------------------------------------------------------------------------- primary vs stress
def test_no_attacker_majority_configuration_reaches_a_primary_block(payload):
    ids = payload["provenance"]["degenerate_experiment_ids"]
    for block in ("overall", "pairwise", "scenario", "client_count", "partition", "ablation"):
        text = json.dumps(payload[block])
        for eid in ids:
            assert eid not in text, f"{eid} appears in {block}"


def test_the_stress_block_holds_exactly_the_attacker_majority_configurations(payload):
    s = payload["stress"]
    assert s["configurations"] == 36
    assert s["label"] == "degenerate stress analysis"
    assert "attacker_count > client_count / 2" in s["definition"]


def test_the_stress_evidence_lives_on_the_robustness_page_only(sources):
    """There is no separate stress page: the attacker-majority evidence is a section of Robustness."""
    assert not (FINAL_DIR / "pages/Stress.jsx").exists()
    users = [p.name for p, t in sources.items() if "d.stress" in t or "payload.stress" in t
             or "data.stress" in t]
    assert users == ["Robustness.jsx"], users
    page = sources[FINAL_DIR / "pages/Robustness.jsx"]
    # the section must come after every primary figure and say that it is excluded from them
    assert page.index("Attacker-majority composition") > page.index("Attacker fraction")
    assert "including every figure above on this page" in page


def test_the_final_surface_has_exactly_eight_research_pages(sources):
    app = sources[FINAL_DIR / "App.jsx"]
    routes = re.findall(r"\{ path: '([^']+)'", app)
    assert routes == ["overview", "methods", "ablation", "robustness", "client-level",
                      "mechanism", "final-evidence", "integrity"], routes
    pages = sorted(p.name for p in (FINAL_DIR / "pages").glob("*.jsx"))
    # EvidenceSource is the shared provenance footer, not a research page
    assert pages == ["Ablation.jsx", "ClientLevel.jsx", "EvidenceSource.jsx", "FinalEvidence.jsx",
                     "Integrity.jsx", "Mechanism.jsx", "Methods.jsx", "Overview.jsx",
                     "Robustness.jsx"], pages


# --------------------------------------------------------------------------- missing data
def test_every_unavailable_item_is_declared_with_its_marker(payload):
    items = payload["unavailable"]
    assert len(items) == 9
    for u in items:
        assert u["marker"] == "NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT"
        assert u["reason"]
    joined = " ".join(u["item"].lower() for u in items)
    for expected in ("blockchain ledger", "standard fedavg", "fedavg + trust", "similarity matrix",
                     "10%", "clean", "shifted", "reproducibility", "component-level ablation"):
        assert expected in joined, expected


def test_unavailable_is_the_only_renderer_of_substitute_text(sources):
    marker = "Not available in the frozen final experiment"
    renderers = [p.name for p, t in sources.items() if marker in t]
    assert renderers == ["Unavailable.jsx"], renderers


def test_no_page_falls_back_to_a_zero_for_a_missing_value(sources):
    """The pattern that would hide a null: `?? 0`, `|| 0` or `: 0` on a metric read."""
    bad = re.compile(r"(\?\?|\|\|)\s*0(?![\dxa-fA-F.])")
    for path, text in sources.items():
        for i, line in enumerate(text.splitlines(), 1):
            code = re.sub(r"//.*$", "", line)
            if bad.search(code) and "rounds?.length" not in code:
                pytest.fail(f"{path.name}:{i} falls back to zero: {line.strip()}")


def test_an_undefined_statistic_survives_as_null_in_the_payload(payload):
    """The `original` scope has no positives, so its recall and F1 must be null, not zero."""
    orig = payload["overall"]["robustness_other_scopes"]["original"]
    for m in METHODS:
        assert orig[m]["recall"].get("undefined", 0) > 0 or orig[m]["recall"].get("n") == 0
    gnn = payload["gnn"]["primary"]["overall"]
    assert gnn["precision"]["undefined"] > 0
    assert gnn["f1"]["undefined"] > 0
    assert gnn["silent_detector_configurations"] > 0


# --------------------------------------------------------------------------- claim boundaries
def test_the_payload_carries_the_claim_boundaries(payload):
    b = payload["claim_boundaries"]
    assert b["headline"] == "the strongest federated approach in the evaluated primary configurations"
    assert "does not outperform the centralized" in b["versus_centralized"]
    assert "detection bundle as a whole" in b["detection_bundle"]
    assert "not an attribution to five components" in b["ablation_split"]
    assert b["gnn"] == "moderate and uneven client-level attribution"
    assert "not universal robustness" in b["attacker_fraction"]
    assert "convergence by round 30 is not claimed" in b["convergence"]
    assert "hypothesis" in b["coordinated_similarity"]
    assert "static per-client prior" in b["trust"]
    assert "hold no blockchain record" in b["ledger"]


def test_the_ablation_page_names_all_four_bundled_components(sources):
    page = sources[FINAL_DIR / "pages/Ablation.jsx"]
    for part in ("Rolling cosine", "dynamic graph", "3-feature GNN", "(1 − P_k)"):
        assert part in page, part
    assert "not_isolated" in page


def test_the_client_level_page_states_its_unit(sources):
    page = sources[FINAL_DIR / "pages/ClientLevel.jsx"]
    assert "client-round" in page
    assert "not</b> record-level" in page or "not record-level" in page


def test_the_mechanism_page_does_not_chart_trust_as_a_trend(sources):
    page = sources[FINAL_DIR / "pages/Mechanism.jsx"]
    assert "static per-client prior" in page or "claim_boundaries.trust" in page
    # No chart may be fed a trust series.
    assert not re.search(r"LineChart[^>]*\bT\b\s*[:=]", page)
    assert "flat by construction" in page


def test_no_page_claims_superiority_over_the_centralized_model(sources):
    for path, text in sources.items():
        low = text.lower()
        for phrase in ("outperforms the centralized", "beats the centralized",
                       "better than the centralized", "superior to the centralized"):
            assert phrase not in low, f"{path.name}: {phrase}"


def test_the_integrity_page_states_that_the_matrix_has_no_ledger(sources, payload):
    page = sources[FINAL_DIR / "pages/Integrity.jsx"]
    assert "ledger: null" in page
    # Whitespace-tolerant: the sentence is line-wrapped in JSX.
    assert re.search(r"holds\s+no\s+blockchain\s+records", page)
    assert payload["integrity"]["matrix_ledger"] is None
    assert payload["integrity"]["runs_with_a_ledger"] == 0
    assert payload["integrity"]["live_demonstration"]["stored_as_research_result"] is False


def test_no_ledger_count_is_attributed_to_the_frozen_experiment(payload):
    runs = [json.loads(p.read_text()) for p in sorted((MATRIX / "runs").glob("*.json"))]
    assert all(m.get("ledger") is None for r in runs for m in r["methods"].values())


# --------------------------------------------------------------------------- routing and rendering
def test_both_routes_respond_and_the_run_route_validates_its_input(client, payload):
    rid = payload["representative_configuration"]
    assert client.get("/api/evaluation/final/run", params={"experiment_id": rid}).status_code == 200
    assert client.get("/api/evaluation/final/run",
                      params={"experiment_id": "no_such_run"}).status_code == 404
    assert client.get("/api/evaluation/final/run",
                      params={"experiment_id": "../../etc/passwd"}).status_code == 400
    assert client.get("/api/evaluation/final/run").status_code == 422


def test_the_run_route_serves_the_stored_detail_unchanged(client, payload):
    rid = payload["representative_configuration"]
    served = client.get("/api/evaluation/final/run", params={"experiment_id": rid}).json()
    stored = json.loads((MATRIX / "runs" / f"{rid}.json").read_text())
    assert served["experiment_id"] == stored["experiment_id"]
    assert served["test_set_sha256"] == stored["test_set_sha256"]
    assert served["attacker_ids"] == stored["attacker_ids"]
    prop = stored["methods"]["proposed"]
    assert served["proposed_detail"]["client_rounds"] == prop["client_rounds"]
    assert served["proposed_detail"]["graph_rounds"] == prop["graph_rounds"]
    for m in METHODS:
        assert served["methods"][m]["test"] == stored["methods"][m]["test"]


def test_the_stored_identities_hold_in_what_the_run_route_serves(client, payload):
    rid = payload["representative_configuration"]
    served = client.get("/api/evaluation/final/run", params={"experiment_id": rid}).json()
    for entry in served["proposed_detail"]["client_rounds"]:
        for c in entry["clients"]:
            assert c["S_k"] == pytest.approx(c["T"] * (1.0 - c["p_malicious"]), abs=1e-9)
        assert sum(c["alpha_k"] for c in entry["clients"]) == pytest.approx(1.0, abs=1e-9)
    for entry in served["proposed_detail"]["graph_rounds"]:
        assert entry["min_similarity"] == 0.30
        assert entry["top_k"] == max(0, min(4, served["client_count"] - 1))


def test_the_entry_and_routes_are_wired(sources):
    html = (ROOT / "dashboard/final.html").read_text()
    assert "/src/final/entry.jsx" in html
    app = sources[FINAL_DIR / "App.jsx"]
    for page in ("Overview", "Methods", "Ablation", "Robustness", "ClientLevel", "Mechanism",
                 "FinalEvidence", "Integrity"):
        assert f"{page}.jsx" in app, page
    assert "Stress.jsx" not in app
    vite = (ROOT / "dashboard/vite.config.js").read_text()
    assert "final.html" in vite
    assert "final.html" in (ROOT / "dashboard/index.html").read_text()


def test_every_page_renders_the_provenance_footer(sources):
    """Every research page still names its own sources -- except the one the user stripped.

    The footer was withdrawn from Methods.jsx on request (UI, 2026-11-29), so that page is exempt here.
    The component, the payload's provenance stanza and the footer on the other seven pages are unchanged.
    """
    exempt = {"EvidenceSource.jsx", "Methods.jsx"}
    pages = sorted(p.name for p in FINAL_DIR.glob("pages/*.jsx"))
    for name in pages:
        if name in exempt:
            continue
        text = sources[FINAL_DIR / "pages" / name]
        assert "<EvidenceSource" in text, name
    assert "<EvidenceSource" not in sources[FINAL_DIR / "pages" / "Methods.jsx"]


def test_the_confusion_matrix_reads_the_frozen_pooled_counts_only(sources):
    """The new confusion-matrix section is a view over the payload, not a computation.

    Added on request (UI, 2026-11-29). Each cell must come from the pooled_confusion_counts stanza the
    aggregator already wrote, so the component may not carry a count of its own, may not average or
    rescale anything, and must not substitute zeros for a method the payload does not cover.
    """
    cm = sources[FINAL_DIR / "components" / "ConfusionMatrix.jsx"]
    assert "pooled_confusion_counts" in cm
    for cell in ("c.tn", "c.fp", "c.fn", "c.tp"):
        assert cell in cm, cell
    for key in ("TN", "FP", "FN", "TP", "Predicted", "Actual clean", "Actual attack"):
        assert key in cm, key
    # no literal count, no silent zero fill, and the methods come from the payload's own order
    assert not re.search(r"=\s*\d{3,}", cm), "a count is written into the component"
    assert "|| 0" not in cm and "?? 0" not in cm
    page = sources[FINAL_DIR / "pages" / "Methods.jsx"]
    assert "<ConfusionMatrix" in page and "methodOrder(d)" in page
    # the pooled stanza's own caveat travels with the section
    assert "pooled_counts?.proposed?.note" in page


# --------------------------------------------------------------------------- historical labelling
def test_the_research_surface_is_named_consistently_and_the_superseded_one_is_not_linked():
    launcher = (ROOT / "dashboard/index.html").read_text()
    # the research surface identifies itself the same way everywhere it is named
    assert "<h2>Research evaluation</h2>" in launcher
    assert "Final research evaluation" not in launcher
    assert "research evaluation" in (ROOT / "dashboard/final.html").read_text()
    assert "Final research evaluation" not in (ROOT / "dashboard/final.html").read_text()
    app = (ROOT / "dashboard/src/final/App.jsx").read_text()
    assert '"brand">Research evaluation<' in app
    # no visible entry point into the superseded evaluation anywhere in the UI
    for f in [launcher, app, (ROOT / "dashboard/src/main/App.jsx").read_text()]:
        assert "/eval.html" not in f
    assert "Historical evaluation" not in launcher
    # but nothing historical is deleted: the page, its only page file and the P14 data all remain
    assert (ROOT / "dashboard/eval.html").is_file()
    assert (ROOT / "dashboard/src/eval/pages/Performance.jsx").is_file()
    assert (ROOT / "results/p14/evaluation_metrics.json").is_file()
    ev = (ROOT / "dashboard/src/eval/App.jsx").read_text()
    assert "Historical Evaluation" in ev and "Superseded Architecture" in ev
    # The link lives in its own component: App.jsx carries exactly one link, back to the main
    # dashboard, which that surface's own pre-existing contract pins and which is left intact.
    assert ev.count("href=") == 1 and "/main.html" in ev
    notice = (ROOT / "dashboard/src/eval/HistoricalNotice.jsx").read_text()
    assert "/final.html" in notice and "View Final Experimental Evaluation" in notice
    assert "<HistoricalNotice />" in ev
    # and the notice is in the sidebar, never after the performance component
    assert ev.index("<HistoricalNotice />") < ev.index("<main>")
    main = (ROOT / "dashboard/src/main/App.jsx").read_text()
    # the final UI patch withdrew the historical navigation from the demonstration shell, so the only
    # research link it carries is the one to the final evaluation
    assert "/final.html" in main and "/eval.html" not in main
    launcher = (ROOT / "dashboard/index.html").read_text()
    assert "Research evaluation" in launcher
    assert launcher.index("/final.html") < launcher.index("/main.html")


def test_the_evaluation_performance_page_was_not_touched():
    """W2 pins that page; this surface must not have altered it."""
    page = ROOT / "dashboard/src/eval/pages/Performance.jsx"
    assert page.is_file()
    assert sorted(p.name for p in (ROOT / "dashboard/src/eval/pages").glob("*.jsx")) == \
        ["Performance.jsx"]
    text = page.read_text()
    assert "/api/evaluation/metrics" in text
    assert "/api/evaluation/final" not in text


# --------------------------------------------------------------------------- read-only
def test_serving_the_final_routes_changes_no_experiment_artifact(client, payload):
    def digest(root: Path) -> str:
        h = hashlib.sha256()
        for p in sorted(root.rglob("*.json")):
            h.update(p.name.encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
        return h.hexdigest()

    watched = [MATRIX / "runs", ROOT / "results/p17/analysis", ROOT / "results/p5/analysis",
               ROOT / "results/p14"]
    before = [digest(w) for w in watched]
    rid = payload["representative_configuration"]
    client.get("/api/evaluation/final")
    client.get("/api/evaluation/final/run", params={"experiment_id": rid})
    client.get("/api/evaluation/metrics")
    assert [digest(w) for w in watched] == before


def test_the_aggregate_carries_no_per_run_or_per_round_duplication(payload):
    """Per-configuration and per-round detail belongs to /api/evaluation/final/run, not here."""
    assert "graph" not in payload and "convergence" not in payload
    text = json.dumps(payload)
    for per_run in ("graph_rounds", "mean_curve", "weights_last_round", "raw_seed_results",
                    "rounds_recorded"):
        assert per_run not in text, per_run

    # `client_rounds` survives only as a COUNT of client-rounds and in prose naming the source; the
    # per-round arrays themselves must not be here. Checked structurally rather than by substring.
    def arrays(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("client_rounds", "graph_rounds") and isinstance(v, list):
                    yield f"{path}.{k}"
                yield from arrays(v, f"{path}.{k}")
        elif isinstance(o, list):
            for v in o:
                yield from arrays(v, path + "[]")

    assert list(arrays(payload)) == []
    # the configuration list is an index, not a second copy of each run's metadata
    for c in payload["configurations"]:
        assert set(c) == {"experiment_id", "degenerate_configuration"}, c


def test_the_aggregation_script_reads_p17_and_writes_only_its_own_output():
    text = (ROOT / "scripts/aggregate_p17_dashboard.py").read_text()
    assert 'OUT = ROOT / "results/p17/dashboard/final_evidence.json"' in text
    writes = re.findall(r"(\w+)\.write_text\(", text)
    assert writes == ["OUT"], writes
    assert "results/p5" not in text and "results/p14" not in text
