"""Phase P8 tests: the two coverage gaps the audit identified, plus the compliance audit and the
frozen-artifact manifest as part of the regression suite."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT, cfg_for

CAL = {"trust.calibration_file": "results/calibration/K10_iid_p4.json",
       "coordination.calibration_file": "results/calibration/coordination_K10_iid_p4.json"}
pytestmark = pytest.mark.skipif(not (ROOT / CAL["trust.calibration_file"]).exists()
                                or not (ROOT / "results/p4/gnn/M8/model.pt").exists(),
                                reason="needs the frozen P4 calibration and GNN artifacts")


@pytest.fixture(scope="module")
def models():
    from fdia.pipeline.p4 import load_models
    return load_models(ROOT / "results/p4/gnn")


def cfg8(scenario, method, rounds=6, **kw):
    return cfg_for(scenario, **{**CAL, "method.name": method, "seeds.run_seed": 100, "fl.rounds": rounds,
                                "fl.save_updates": False, "fl.save_global_models": False, **kw})


# --------------------------------------------------------------- gap 1: recovery after exclusion
def test_an_excluded_client_still_participates_and_can_be_re_admitted(prepared, models):
    """The guide's surveillance property: exclusion is per round, never a ban. An excluded client keeps
    receiving the global model, keeps being scored, and regains aggregation weight once its trust recovers."""
    from fdia.pipeline.p5 import run_p5
    out = run_p5(cfg8("A_single", "M5"), ROOT, prepared, models, None, "p8")
    led = out["ledger"]
    per = {}
    for rd in led:
        for c in rd["clients"]:
            per.setdefault(c["client_id"], []).append(
                {"round": rd["round"], "excluded": c["excluded"], "weight": c["weight"],
                 "trust": c["trust"], "reliability": c["reliability"]})
    excluded = {c: [r["round"] for r in v if r["excluded"]] for c, v in per.items()}
    excluded = {c: rs for c, rs in excluded.items() if rs}
    assert excluded, "no client was excluded, so the property cannot be demonstrated"
    for c, rounds in excluded.items():
        first = min(rounds)
        later = [r for r in per[c] if r["round"] > first]
        assert later, f"{c} was excluded in the final round only"
        # still scored in every later round: a trust value is present for each
        assert all(r["trust"] is not None for r in later), c
        # and the client is never dropped from the round record
        assert len(per[c]) == len(led), c
    # no permanent-removal mechanism exists at all: the approved optional quarantine was never implemented,
    # so an exclusion can only ever last one round
    cfg = cfg8("A_single", "M5")
    assert not hasattr(cfg.trust, "quarantine_after_rounds")
    for mod in ("decision/decider.py", "fl/server.py", "fl/runner.py"):
        src = (ROOT / "src/fdia" / mod).read_text()
        assert "quarantine" not in src.lower(), mod


def test_a_recovering_client_regains_weight_after_exclusion(prepared, models):
    """Forced through a strict threshold: a client excluded in early rounds is re-admitted with positive weight
    once its trust memory climbs back above T_min."""
    from fdia.pipeline.p5 import run_p5
    doc = json.loads((ROOT / CAL["trust.calibration_file"]).read_text())
    hi = doc["methods"]["M4"]["selected"]["T_susp"]              # a stricter-than-calibrated bar
    doc["methods"]["M4"]["selected"]["T_min"] = hi
    tmp = ROOT / "results/p8/_test_strict_calibration.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(doc))
    try:
        out = run_p5(cfg8("D_on_off", "M4", rounds=10,
                          **{"trust.calibration_file": str(tmp.relative_to(ROOT))}),
                     ROOT, prepared, models, None, "p8")
    finally:
        tmp.unlink(missing_ok=True)
    led = out["ledger"]
    per = {}
    for rd in led:
        for c in rd["clients"]:
            per.setdefault(c["client_id"], []).append((rd["round"], c["excluded"], c["weight"]))
    recovered = {}
    for c, v in per.items():
        ex = [r for r, e, w in v if e]
        if not ex:
            continue
        after = [(r, w) for r, e, w in v if r > min(ex) and not e and w > 0]
        if after:
            recovered[c] = after[0]
    assert recovered, ("no client regained positive weight after exclusion; with a strict T_min and an on-off "
                       f"attack at least one should recover. exclusions: "
                       f"{ {c: [r for r, e, _ in v if e] for c, v in per.items()} }")
    for c, (rnd, w) in recovered.items():
        assert w > 0 and rnd > 1


# --------------------------------------------------------------- gap 2: epsilon
def test_aggregation_epsilon_is_1e_12_everywhere():
    """The approved safe-fallback guard: sum a_k <= 1e-12 keeps the previous global model."""
    from fdia.api.whatif import EPSILON
    from fdia.config import MethodCfg
    cfg = cfg_for()
    assert cfg.method.aggregation_epsilon == 1e-12
    assert MethodCfg().aggregation_epsilon == 1e-12
    assert EPSILON == 1e-12
    src = (ROOT / "src/fdia/decision/decider.py").read_text()
    assert "self.eps" in src and "total <= self.eps" in src


def test_the_epsilon_guard_fires_at_the_configured_value(prepared, models):
    """A round whose weights sum below epsilon falls back; one just above it aggregates normally."""
    from fdia.decision.decider import Decider
    from fdia.decision.methods import METHODS
    from fdia.fl.server import RoundState

    import torch

    class FakeUpdate:
        def __init__(self, cid, n):
            self.client_id, self.n_samples = cid, n
            self.delta = torch.zeros(4)                      # server_view only needs a delta vector

    class FakeTrust:
        def __init__(self, vals):
            class H:
                def __init__(self, rounds):
                    self.rounds = rounds
            self.histories = {"M5": H([{"round": 1, "clients": [
                {"client_id": c, "T": None, "T_cur": v, "T_mem": v, "z": 0.0, "trust_variance": 0.0,
                 "stability": 1.0, "reliability": 0.5, "excluded": False, "exclusion_reason": None,
                 "suspicious": False, "variance_excluded": False} for c, v in vals.items()]}])}

    ids = ["c00", "c01"]
    for trust_value, expect_fallback in ((1e-20, True), (1e-6, False)):
        d = Decider(METHODS["M5"], FakeTrust({c: trust_value for c in ids}), None, None,
                    cap_factor=2.0, epsilon=1e-12)
        st = RoundState(1, {}, [FakeUpdate(c, 10) for c in ids], None, None, 0.0)
        dec = d(st)
        assert dec.fallback is expect_fallback, (trust_value, dec.weights)
        if expect_fallback:
            assert all(v == 0.0 for v in dec.normalised.values())
        else:
            assert abs(sum(dec.normalised.values()) - 1.0) < 1e-9


# --------------------------------------------------------------- the audit and the manifest
@pytest.mark.skipif(not (ROOT / "results/p8/compliance.json").exists(),
                    reason="run scripts/audit_p8.py first")
def test_the_compliance_audit_has_no_failure():
    d = json.loads((ROOT / "results/p8/compliance.json").read_text())
    failed = [r["id"] for r in d["results"] if r["verdict"] == "FAIL"]
    assert not failed, f"failing compliance checks: {failed}"
    assert d["counts"]["PASS"] >= 60 and d["p5_matrix_rerun"] is False
    sections = {r["section"] for r in d["results"]}
    assert sections == {"trust", "coordination", "gnn", "decision", "blockchain", "dashboard",
                        "reproducibility"}
    for r in d["results"]:
        assert r["evidence"], r["id"]                        # every verdict carries evidence


@pytest.mark.skipif(not (ROOT / "results/p8/frozen_manifest.json").exists(),
                    reason="run scripts/freeze_manifest.py first")
def test_the_frozen_manifest_covers_every_phase_and_still_verifies():
    man = json.loads((ROOT / "results/p8/frozen_manifest.json").read_text())
    phases = man["frozen"]["phases"]
    assert set(phases) == {"P0 data preparation", "P1 federated core", "P2 trust layer", "P3 coordination",
                           "P4 GNN", "P5 integrated matrix", "P6 ledger", "calibration (P2-P5)"}
    assert man["frozen"]["files"] == len(man["files"]) > 18000
    assert "not the package contents manifest" in man["not_this"]
    # the manifest records the mutable source tree separately and never as frozen
    assert "src" in man["mutable_reference"]["paths"] and "results" not in str(man["mutable_reference"]["paths"])
    # --complete requires the whole frozen tree. The submission package ships a subset by design, so there
    # the verifier runs in present-only mode and must still find every shipped artifact identical.
    complete = all((ROOT / k).is_file() for k in man["files"])
    args = ["--complete"] if complete else []
    r = subprocess.run([sys.executable, "scripts/verify_frozen.py", *args,
                        "--json", "results/p8/_test_frozen_verification.json"],
                       cwd=ROOT, capture_output=True, text=True,
                       env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin:/usr/local/bin"})
    out = ROOT / "results/p8/_test_frozen_verification.json"
    try:
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        doc = json.loads(out.read_text())
        assert doc["verdict"] == "OK"
        assert doc["files_changed"] == [] and doc["files_added_inside_a_frozen_path"] == []
        assert doc["files_verified_identical"] == doc["files_present"]
        if complete:
            assert doc["files_present"] == doc["manifest_files"]
        else:
            assert doc["files_present"] > 0 and doc["files_not_shipped"]
    finally:
        out.unlink(missing_ok=True)


def test_p8_scripts_write_only_under_results_p8():
    """Every P8 script's output defaults sit under results/p8, and none deletes or moves a tree."""
    import ast
    import re
    for name in ("audit_p8.py", "freeze_manifest.py", "verify_frozen.py"):
        src = (ROOT / "scripts" / name).read_text()
        for bad in ("shutil.rmtree", "os.remove", "shutil.move", "os.rename", "shutil.copytree"):
            assert bad not in src, (name, bad)
        defaults = re.findall(r'add_argument\("--(?:out|json|md)",\s*default="([^"]+)"', src)
        assert defaults, name
        for d in defaults:
            assert d.startswith("results/p8/"), (name, d)
        # a write target is either one of those CLI defaults or an explicit results/p8 path
        tree = ast.parse(src)
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and \
                    n.func.attr in ("write_text", "write_bytes"):
                seg = ast.get_source_segment(src, n) or ""
                assert ("a.json" in seg or "a.md" in seg or "a.out" in seg or "out" in seg
                        or "path" in seg or "results/p8" in seg or "tmp" in seg), (name, seg[:90])
