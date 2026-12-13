"""Phase P12: the 230 V measurement baseline and the fixed cosine-similarity edge rule.

Two changes, kept strictly apart from each other and from the research path:
  * a measurement-level voltage assessment against a 230 V nominal reference, implemented once in
    `fdia.demo.measurement` and never an input to the detector;
  * graph edges on the demonstration path built at an absolute cosine-similarity threshold of 0.8 with a
    strictly-greater comparison, leaving the approved calibrated rule untouched for every research run.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT, cfg_for

DASH = ROOT / "dashboard"
DEMO_PAGES = DASH / "src/demo/pages"


# ======================================================================== the voltage bands
@pytest.mark.parametrize("volts,expected", [
    (170, "malicious"), (190, "malicious"), (200, "suspicious"), (210, "trusted"), (230, "trusted"),
    (250, "trusted"), (258, "suspicious"), (270, "malicious"), (290, "malicious"),
])
def test_the_required_voltage_classifications(volts, expected):
    from fdia.demo.measurement import classify_voltage
    assert classify_voltage(volts) == expected


@pytest.mark.parametrize("volts,expected", [
    (0, "malicious"), (-50, "malicious"),
    (195.49, "malicious"), (195.5, "suspicious"),        # 85% of 230
    (206.99, "suspicious"), (207.0, "trusted"),          # 90% of 230
    (253.0, "trusted"), (253.01, "suspicious"),          # 110% of 230
    (264.5, "suspicious"), (264.51, "malicious"),        # 115% of 230
    (1000, "malicious"),
])
def test_the_band_boundaries_are_exact(volts, expected):
    from fdia.demo.measurement import classify_voltage
    assert classify_voltage(volts) == expected


def test_the_bands_are_fractions_of_the_nominal_reference():
    from fdia.demo.measurement import NOMINAL_VOLTAGE, band_edges, reference
    assert NOMINAL_VOLTAGE == 230.0
    e = band_edges()
    assert e == {"malicious_low": 195.5, "suspicious_low": 207.0,
                 "suspicious_high": 253.0, "malicious_high": 264.5}
    # derived from the reference, not written out as constants
    assert e["malicious_low"] == pytest.approx(230.0 * 0.85)
    assert e["suspicious_low"] == pytest.approx(230.0 * 0.90)
    assert e["suspicious_high"] == pytest.approx(230.0 * 1.10)
    assert e["malicious_high"] == pytest.approx(230.0 * 1.15)
    # a different reference moves every edge with it
    assert band_edges(240.0)["suspicious_low"] == pytest.approx(240.0 * 0.90)
    ref = reference()
    assert ref["nominal_voltage"] == 230.0 and len(ref["bands"]) == 5
    assert "not a variation figure" in ref["note"]


def test_the_bands_are_never_described_as_a_variation():
    """The project must not call 195.5-264.5 V an "85% variation"."""
    for f in [ROOT / "src/fdia/demo/measurement.py", *sorted(DEMO_PAGES.glob("*.jsx")),
              ROOT / "docs/DEMO.md", ROOT / "docs/OVERVIEW.md"]:
        text = f.read_text()
        assert not re.search(r"85\s*%\s*variation", text, re.I), f.name
        assert not re.search(r"variation\s+of\s+85", text, re.I), f.name


def test_the_classification_lives_in_the_backend_not_the_interface():
    """One implementation, in the domain layer. The pages display what the system computed."""
    for f in sorted(DEMO_PAGES.glob("*.jsx")) + [DASH / "src/lib/DemoContext.jsx"]:
        text = f.read_text()
        for edge in ("195.5", "207", "253", "264.5", "0.85", "1.15"):
            assert edge not in text, f"{f.name} writes band edge {edge} into the interface"
    # P13: the interface no longer classifies at all. The assessment arrives from the API, already labelled,
    # and is displayed only after the run.
    ci = (DEMO_PAGES / "ClientInput.jsx").read_text()
    for gone in ("ref_.edges", "malicious_low", "voltage_reference", "Trusted", "Suspicious", "Malicious"):
        assert gone not in ci, f"ClientInput still classifies: {gone}"
    # both result pages render the label the backend computed, never one they derive themselves
    for page_name, field in (("TrustGnn", "va.label"), ("FinalResult", "c.measurement_label")):
        t = (DEMO_PAGES / f"{page_name}.jsx").read_text()
        assert field in t, f"{page_name} must display the label the backend computed ({field})"


def test_the_api_serves_the_reference_and_the_per_client_assessment(demo_client):
    cfg = demo_client.get("/api/demo/config").json()
    ref = cfg["voltage_reference"]
    assert ref["nominal_voltage"] == 230.0 and ref["feature"] == "Voltage (V)"
    assert [b["assessment"] for b in ref["bands"]] == ["malicious", "suspicious", "trusted",
                                                       "suspicious", "malicious"]
    run = _run(demo_client, {"c00": 170, "c01": 200, "c02": 230, "c03": 258, "c04": 290})
    got = {c["client_id"]: (c["voltage"], c["measurement_assessment"]) for c in run["clients"]}
    assert got == {"c00": (170.0, "malicious"), "c01": (200.0, "suspicious"), "c02": (230.0, "trusted"),
                   "c03": (258.0, "suspicious"), "c04": (290.0, "malicious")}
    for c in run["clients"]:
        assert c["measurement_label"] in ("Trusted", "Suspicious", "Malicious")


def test_the_voltage_band_rule_is_not_the_trust_formula(demo_client):
    """The band classifier must stay a display rule, distinct from the trust calculation.

    The finalized architecture makes a client's voltage the *input* to trust, so the earlier contract --
    that no voltage reaches trust, the graph, the GNN or the weights -- no longer holds and is not
    asserted here. What must still hold, and is asserted, is that the demonstration's trusted /
    suspicious / malicious band classifier is not the trust formula and does not set a detector status:
    trust is the continuous T = 1 / (1 + mean|V - 230|) over the client's own records, computed in the
    trust package, while the bands remain a separate field for display.
    """
    run = _run(demo_client, {"c00": 170, "c01": 200, "c02": 230, "c03": 258, "c04": 290})
    # every detector figure is present and is the pipeline's own
    for c in run["clients"]:
        assert isinstance(c["trust"], (int, float)) and 0.0 <= c["p_malicious"] <= 1.0
        assert c["status"] in ("genuine", "suspicious", "fdia_attacker")
    assert sum(c["weight"] for c in run["clients"]) == pytest.approx(1.0, abs=1e-9)
    # the two assessments are distinct fields, and at least one client shows they can disagree
    assert any(c["measurement_assessment"] != {"genuine": "trusted", "suspicious": "suspicious",
                                               "fdia_attacker": "malicious"}[c["status"]]
               for c in run["clients"]), "the two assessments agreed on every client by coincidence"
    # the assessment is computed after the run, and never passed to a component
    src = (ROOT / "src/fdia/pipeline/p9_demo.py").read_text()
    body = src[src.index("def demo_run"):]
    assert body.index("runner.run(write=False)") < body.index("voltage_assessments(measurements")
    fn = src[src.index("def voltage_assessments"):src.index("@dataclass")]
    code = fn[fn.index('"""', fn.index('"""') + 3) + 3:]
    for leak in ("decider", "trust", "observer", "p_malicious", "excluded", "weight", "graph"):
        assert leak not in code, f"{leak} is used by voltage_assessments"
    import inspect
    from fdia.coordination.observer import CoordinationObserver
    from fdia.decision.decider import Decider
    from fdia.gnn.observer import GNNInferenceObserver
    # The band classifier is not the trust formula, and the band labels never reach a component.
    band = (ROOT / "src/fdia/demo/measurement.py").read_text()
    trust_src = (ROOT / "src/fdia/trust/voltage.py").read_text()
    for name in ("classify_voltage", "band_edges", "MEASUREMENT_LABELS", "measurement"):
        assert name not in trust_src.split('"""')[2], f"the trust calculator uses the band rule: {name}"
    assert "1.0 / (1.0 + d)" in trust_src and "0.85" not in trust_src and "1.15" not in trust_src
    assert "trusted" in band and "malicious" in band                 # the bands still exist, for display
    # the components other than trust still take no measurement input
    for cls in (CoordinationObserver, GNNInferenceObserver, Decider):
        params = set(inspect.signature(cls.__init__).parameters)
        assert not (params & {"voltage", "measurement_assessment", "nominal_voltage", "measurements"}), \
            cls.__name__
    feats = (ROOT / "src/fdia/gnn/features.py").read_text()
    for bad in ("voltage", "Voltage", "nominal", "assessment"):
        assert bad not in feats, f"{bad} reached the GNN feature builder"
    # and no range comparison sets a detector status anywhere
    for bad in ('status = "fdia_attacker"', "excluded = True", "if voltage", "if v <"):
        assert bad not in body, bad


# ======================================================================== the 0.8 edge rule
def _unit_pair(cos: float) -> np.ndarray:
    """Two unit vectors whose cosine similarity is exactly `cos`."""
    t = np.arccos(np.clip(cos, -1.0, 1.0))
    return np.array([[1.0, 0.0], [np.cos(t), np.sin(t)]])


@pytest.mark.parametrize("sim,edges", [
    (0.90, 1), (0.81, 1), (0.8001, 1),        # strictly greater than 0.8 -> edge
    (0.80, 0), (0.79, 0),                     # 0.8 itself and below -> no edge
])
def test_a_fixed_threshold_creates_an_edge_only_above_it(sim, edges):
    from fdia.coordination.graph import build_graph
    g = build_graph(_unit_pair(sim), kappa=3.0, fixed_threshold=0.8)
    assert len(g.edges()) == edges
    assert g.theta == 0.8


def test_the_edge_rule_is_cosine_similarity_of_the_client_updates():
    from fdia.coordination.graph import build_graph, cosine_matrix
    rng = np.random.default_rng(12)
    D = rng.normal(size=(6, 40))                         # six clients' update vectors
    S = cosine_matrix(D)
    g = build_graph(D, kappa=3.0, fixed_threshold=0.8)
    n = S.shape[0]
    expected = {(i, j) for i in range(n) for j in range(i + 1, n) if S[i, j] > 0.8}
    assert {(min(a, b), max(a, b)) for a, b, _ in g.edges()} == expected
    # symmetric, no self-loops, weights are the similarities themselves
    assert np.allclose(g.S, g.S.T) and not g.A.diagonal().any()
    for a, b, w in g.edges():
        assert w == pytest.approx(S[a, b])
    # deterministic
    assert build_graph(D, 3.0, 0.8).A.tolist() == g.A.tolist()


def test_the_demonstration_builds_the_dynamic_graph_and_records_the_rule(demo_client):
    """The live path's graph rule. The fixed 0.8 threshold this test once asserted was removed from this
    path when the dynamic graph replaced it; the rule now recorded is the rolling average with the 0.30
    inclusive eligibility and the per-source top-K."""
    from fdia.pipeline.p9_demo import DEMO_DYNAMIC_GRAPH
    assert DEMO_DYNAMIC_GRAPH is True
    cfg = demo_client.get("/api/demo/config").json()
    assert cfg["graph"]["min_similarity"] == 0.30
    assert cfg["graph"]["comparison"] == "rolling average >= threshold"
    assert cfg["graph"]["similarity_source"] == "rolling_5_round"
    assert cfg["graph"]["top_k_rule"] == "min(4, K - 1)"
    run = _run(demo_client, {"c00": 170, "c01": 200, "c02": 230, "c03": 258, "c04": 290}, rounds=6)
    g = demo_client.get(f"/api/demo/runs/{run['_token']}/gnn").json()
    graph = g["graph"]
    assert graph["similarity_source"] == "rolling_5_round"
    assert graph["similarity_threshold"] == 0.30
    assert graph["edge_comparison"] == "rolling average >= threshold"
    assert graph["fixed_similarity_threshold"] is None
    # every edge, in every round, is an eligible pair that its source or its target actually selected
    for gr in g["graph_rounds"]:
        ids = gr["client_ids"]
        idx = {c: i for i, c in enumerate(ids)}
        S = gr["similarity_matrix"]
        top_k = min(4, len(ids) - 1)
        assert gr["top_k"] == top_k
        selected = {(min(src, t["target"]), max(src, t["target"]))
                    for src, picks in gr["selections"].items() for t in picks}
        drawn = {(min(e["source"], e["target"]), max(e["source"], e["target"])) for e in gr["edges"]}
        assert drawn == selected, gr["round"]
        for src, picks in gr["selections"].items():
            assert len(picks) <= top_k
            for t in picks:
                assert S[idx[src]][idx[t["target"]]] >= 0.30


def test_the_gnn_consumes_the_same_graph(demo_client):
    """The edges the GNN receives are the ones the rule produced - one graph, not two."""
    run = _run(demo_client, {"c00": 170, "c02": 230, "c04": 290}, rounds=4)
    g = demo_client.get(f"/api/demo/runs/{run['_token']}/gnn").json()
    from fdia.gnn.features import graph_edges
    last = g["graph"]
    ei, ew = graph_edges(last, last["client_ids"])
    assert ei.shape[0] == 2 and ei.shape[1] == 2 * len(last["edges"])     # both directions
    assert len(ew) == ei.shape[1]
    # the observer that feeds the GNN reads the coordination observer's graph, so there is a single source
    gobs = (ROOT / "src/fdia/gnn/observer.py").read_text()
    assert "graph_edges(self.coord.graphs[-1], ids)" in gobs


def test_the_edge_threshold_is_not_the_malicious_probability_threshold(demo_client):
    run = _run(demo_client, {"c02": 230}, rounds=4)
    g = demo_client.get(f"/api/demo/runs/{run['_token']}/gnn").json()
    assert g["graph"]["similarity_threshold"] == 0.30
    p_thr = g["gnn"]["p_thr"]
    # the client-level GNN's own threshold, selected on the validation split under a 5% FPR budget
    assert p_thr != 0.30 and 0.0 < p_thr < 1.0
    assert g["gnn"]["p_thr_selected_on"]
    # the interface states that the two are different quantities, without showing the model's own
    # probability threshold (P14 removed that from the primary UI)
    page = (DEMO_PAGES / "TrustGnn.jsx").read_text()
    assert "edge-creation threshold" in page
    assert "separate quantity from the detection model" in page
    assert "p_thr" not in page


# ======================================================================== research isolation
def test_the_research_path_keeps_the_calibrated_rule():
    """Default behaviour is unchanged: no fixed threshold, inclusive comparison, same thresholds."""
    from fdia.coordination.detector import CoordinationDetector
    from fdia.coordination.graph import build_graph, relative_threshold
    import inspect

    # the parameter defaults to None everywhere, so every existing research call is untouched
    assert inspect.signature(build_graph).parameters["fixed_threshold"].default is None
    assert inspect.signature(CoordinationDetector.__init__) \
        .parameters["fixed_similarity_threshold"].default is None
    from fdia.pipeline.p5 import build_components
    assert inspect.signature(build_components).parameters["fixed_similarity_threshold"].default is None

    rng = np.random.default_rng(5)
    D = rng.normal(size=(8, 40))
    g = build_graph(D, kappa=3.0)                       # research default
    from fdia.coordination.graph import cosine_matrix, pair_values
    S = cosine_matrix(D)
    theta, med, mad = relative_threshold(S, 3.0)
    assert g.theta == pytest.approx(theta)
    pv = pair_values(S)
    raw = float(np.median(np.abs(pv - np.median(pv))))
    assert g.mad == pytest.approx(raw)                  # still the raw MAD, no 1.4826
    assert theta == pytest.approx(float(np.median(pv)) + 3.0 * raw)
    # inclusive comparison preserved for the calibrated rule
    n = S.shape[0]
    expected = {(i, j) for i in range(n) for j in range(i + 1, n) if S[i, j] >= theta}
    assert {(min(a, b), max(a, b)) for a, b, _ in g.edges()} == expected


def test_no_config_field_was_added_so_stored_run_ids_are_unchanged():
    """A Config field would change config_hash for every run and so every stored P5 run id."""
    from fdia.config import config_hash
    cfg = cfg_for()
    assert "fixed_similarity_threshold" not in cfg.coordination.model_dump()
    assert "similarity_threshold" not in cfg.coordination.model_dump()
    assert "nominal_voltage" not in json.dumps(cfg.model_dump(mode="json"))
    # a sampled stored run still re-derives its recorded hash
    from fdia.pipeline.p5_matrix import cal_key, cal_overrides, job_cfg
    row = json.loads((ROOT / "results/p5/index/main.jsonl").read_text().splitlines()[0])
    job = {k: row[k] for k in ("set", "method", "scenario", "seed", "K", "partition", "fraction", "role",
                               "reference", "setting")}
    if job["scenario"] == "clean" or job["fraction"] in (0.0, None):
        job["fraction"] = None
    h = config_hash(job_cfg(ROOT, job, cal_overrides(ROOT, *cal_key(job))))
    assert h == row["config_hash"]
    assert row["run_id"].endswith(h[:8])


def test_the_research_methods_and_evaluation_are_untouched(demo_client):
    from fdia.decision.methods import METHODS
    core = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]
    assert all(m in METHODS for m in core), sorted(METHODS)
    # the leave-one-out ablation variants are still registered alongside them
    assert any(m.startswith("M8-") for m in METHODS)
    # spec.gnn names the stored model to load; the G7/G8 variant label is reported separately
    assert METHODS["M8"].gnn == "M8" and METHODS["M8"].needs_coordination_observer
    assert METHODS["M7"].gnn == "M7" and METHODS["M1"].gnn is None
    assert METHODS["M1"].needs_trust is False
    for ep in ("/api/evaluation/summary", "/api/evaluation/methods", "/api/evaluation/paired",
               "/api/evaluation/ablation", "/api/evaluation/sensitivity", "/api/runs/facets"):
        assert demo_client.get(ep).status_code == 200, ep
    assert demo_client.get("/api/runs?limit=1").json()["total"] == 2570
    # attack generation and ground truth remain where the research path needs them
    assert (ROOT / "src/fdia/attacks/ground_truth.py").is_file()
    p5 = (ROOT / "src/fdia/pipeline/p5.py").read_text()
    assert "build_ground_truth" in p5 and "client_level" in p5


def test_the_primary_interface_shows_no_internal_method_identifier():
    for f in [DASH / "src/main/App.jsx", DASH / "src/lib/DemoContext.jsx",
              *sorted(DEMO_PAGES.glob("*.jsx"))]:
        text = f.read_text()
        for bad in (r"\bM8\b", r"\bM7\b", r"\bG8\b", r"\bG7\b", r"M1[–-]M8", r"\bM5\b", r"\bM6\b"):
            assert not re.search(bad, text), (f.name, bad)
    # the method is still available internally
    from fdia.pipeline.p9_demo import DEMO_METHOD
    assert DEMO_METHOD == "M8"


# ======================================================================== helpers
@pytest.fixture(scope="module")
def demo_client():
    from fastapi.testclient import TestClient
    from fdia.api.app import create_app
    return TestClient(create_app(ROOT))


def _run(client, volts: dict, rounds: int = 8) -> dict:
    body = {"num_clients": 5, "rounds": rounds, "seed": 900,
            "measurements": {c: {"Voltage (V)": float(v)} for c, v in volts.items()}}
    token = client.post("/api/demo/run", json=body).json()["token"]
    for _ in range(400):
        st = client.get(f"/api/demo/runs/{token}/status").json()
        if st["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert st["status"] == "done", st
    run = client.get(f"/api/demo/runs/{token}").json()
    run["_token"] = token
    return run


pytestmark = pytest.mark.skipif(not (ROOT / "results/p4/gnn/M8/model.pt").exists()
                                or not (ROOT / "results/calibration/K5_iid_p5.json").exists(),
                                reason="needs the frozen P4 GNN artifacts and the K=5 calibration")
