"""Build the P8 submission package and its contents manifest.

Selection rule (deliberate, and recorded in the package itself):

  INCLUDED
    * source, configuration, tests, scripts, documentation, README, requirements
    * the raw dataset, so any run can be reproduced from scratch
    * the complete P5 index (all 2,570 runs, one JSONL line each) and the complete P5 analysis - these drive
      the whole evaluation dashboard, so every matrix-wide figure stays available
    * all calibration artifacts
    * the P4 artifacts a run needs: both GNN models with their scalers, selected thresholds, configs and
      validation metrics (not the regenerable graph tensors)
    * all twelve P6 ledgers
    * the demonstration runs: every method on every scenario at the demonstration cell
      (K=10, IID, seed 100, default attacker fraction) plus the twelve runs the ledgers reference
    * the P8 validation artifacts, including the frozen manifest over the COMPLETE artifact tree
    * the dashboard and API source

  EXCLUDED, and why
    * the bulk of results/p5/runs - 978 MB of per-round records; the index keeps every run's metrics
    * results/p5/repro_runs - 91 MB of P5 reproducibility comparison copies, already summarised in repro.json
    * the P4 graph tensors (results/p4/data, results/p4/runs) - regenerable from the dataset by scripts/run_p4.py
    * results/p1, results/p2, results/p3, results/runs - superseded by the P5 matrix
    * node_modules, virtual environments, caches, temporary files, secrets

The frozen manifest (results/p8/frozen_manifest.json) still covers the complete P0-P7 tree, including the
artifacts excluded here, so what is missing from the package is visible rather than implicit. This script
writes the contents manifest, which is a different document: what the package actually carries.

Usage: PYTHONPATH=src python scripts/package_p8.py [--out dist] [--name fdia-tafl-submission]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_CELL = {"K": 10, "partition": "iid", "seed": 100}
DEFAULT_FRACTIONS = (None, 0.2)

INCLUDE_TREES = [
    "src", "tests", "scripts", "config", "docs",
    "dashboard/src", "dashboard/scripts", "dashboard/public",
    "data/raw",
    "results/calibration",
    "results/p5/index", "results/p5/analysis",
    "results/p14",
    "results/p6",
    "results/p8",
    # the final research evaluation: the frozen experiment's analysis and the dashboard's payload.
    # The 312 per-run files are not shipped; the payload and the analysis carry every displayed figure.
    "results/p17/analysis", "results/p17/dashboard",
]
INCLUDE_FILES = [
    "README.md", "requirements.txt", "requirements-api.txt",
    "dashboard/package.json", "dashboard/package-lock.json", "dashboard/vite.config.js",
    "dashboard/index.html", "dashboard/main.html", "dashboard/eval.html", "dashboard/final.html",
    "results/p5/P5_RESULTS.md",
    "results/p4/test_summary.json", "results/p4/verify_p4.json",
]
# every P4 artifact a stored run needs at inference time: the two models, their scalers, their selected
# thresholds, their configs and their validation metrics. The regenerable graph tensors are NOT here.
REQUIRED = [f"results/p4/gnn/{m}/{f}" for m in ("M7", "M8")
            for f in ("model.pt", "scaler.json", "threshold.json", "config.json",
                      "validation_metrics.json", "training_curve.json")] + [
    "README.md", "requirements.txt", "requirements-api.txt",
    "docs/OVERVIEW.md", "docs/LIMITATIONS.md", "docs/DEMO.md",
    "src/fdia/pipeline/p9_demo.py", "src/fdia/api/demo.py",
    "src/fdia/demo/__init__.py", "src/fdia/demo/measurement.py", "tests/test_p12.py",
    "tests/test_p14.py", "tests/scripts_aggregate.py",
    "scripts/aggregate_eval_metrics.py", "results/p14/evaluation_metrics.json",
    "dashboard/src/eval/pages/Performance.jsx",
    "dashboard/src/lib/DemoContext.jsx", "dashboard/src/main/App.jsx",
    "dashboard/scripts/smoke-demo.mjs", "tests/test_p9.py",
    *[f"dashboard/src/demo/pages/{n}.jsx" for n in
      ("Overview", "ClientInput", "Training", "TrustGnn", "Aggregation", "Blockchain", "FinalResult")],
    "config/default.yaml", "config/ledger.yaml",
    "results/p5/index/main.jsonl", "results/p5/analysis/summary.json", "results/p5/P5_RESULTS.md",
    "results/p6/index.json", "results/calibration/K10_iid_p4.json",
    "results/p8/compliance.json", "results/p8/P8_COMPLIANCE.md", "results/p8/frozen_manifest.json",
    "results/p8/reproducibility.json",
    "dashboard/package.json", "dashboard/main.html", "dashboard/eval.html",
    # the final research evaluation surface
    "dashboard/final.html", "dashboard/src/final/entry.jsx", "dashboard/src/final/App.jsx",
    "dashboard/src/final/lib/source.js", "dashboard/src/final/final.css",
    "dashboard/src/eval/HistoricalNotice.jsx",
    "scripts/aggregate_p17_dashboard.py", "results/p17/dashboard/final_evidence.json",
    "results/p17/analysis/analysis.json", "results/p17/analysis/evidence_audit.json",
    "tests/test_p18_final_dashboard.py",
    *[f"dashboard/src/final/pages/{n}.jsx" for n in
      ("Overview", "Methods", "Ablation", "Robustness", "ClientLevel", "Mechanism",
       "FinalEvidence", "Integrity", "EvidenceSource")],
]
EXCLUDE_NAMES = {"__pycache__", ".pytest_cache", "node_modules", "dist", ".git", ".venv", "venv",
                 ".env", ".DS_Store", ".ipynb_checkpoints", "htmlcov", ".mypy_cache", ".ruff_cache"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".log", ".tmp", ".swp", ".pem", ".key"}
EXCLUDE_FILENAMES = {".env", ".env.local", "secrets.json", "credentials.json", "id_rsa", ".npmrc"}
# recorded so the report can state what was left out and why
EXCLUDED_WITH_REASON = {
    "results/p5/runs (except the demonstration runs)": "978 MB of per-round records; every run's metrics "
                                                       "remain in results/p5/index",
    "results/p5/repro_runs": "91 MB of P5 reproducibility copies; summarised in analysis/repro.json",
    "results/p4/data, results/p4/runs": "regenerable P4 graph tensors (90 MB); rebuild with scripts/run_p4.py",
    "results/p1, results/p2, results/p3, results/runs": "earlier-phase outputs superseded by the P5 matrix",
    "node_modules, .venv, __pycache__, caches, temporary files, secrets": "never distributed",
}


def demo_runs() -> list[tuple[str, str]]:
    """The demonstration runs: the ledger-referenced twelve, plus the full method x scenario slice at the
    demonstration cell. Returned as (set, run_id)."""
    out = {(r["set"], r["run_id"])
           for r in json.loads((ROOT / "results/p6/index.json").read_text())["runs"]}
    for line in (ROOT / "results/p5/index/main.jsonl").read_text().splitlines():
        r = json.loads(line)
        if all(r[k] == v for k, v in DEMO_CELL.items()) and r.get("fraction") in DEFAULT_FRACTIONS:
            out.add((r["set"], r["run_id"]))
    return sorted(out)


def keep(p: Path) -> bool:
    return (not any(part in EXCLUDE_NAMES for part in p.parts)
            and p.suffix not in EXCLUDE_SUFFIX and p.name not in EXCLUDE_FILENAMES)


def gather() -> tuple[list[Path], list[tuple[str, str]]]:
    files: set[Path] = set()
    for rel in INCLUDE_TREES:
        base = ROOT / rel
        if base.exists():
            files.update(f for f in base.rglob("*") if f.is_file() and keep(f))
    for rel in INCLUDE_FILES + REQUIRED:
        f = ROOT / rel
        if f.is_file() and keep(f):
            files.add(f)
    # fail loudly rather than shipping a package that silently lacks a required artifact
    gone = [r for r in REQUIRED if not (ROOT / r).is_file()]
    if gone:
        raise SystemExit("required artifacts are missing from the source tree, so no package was written:\n  "
                         + "\n  ".join(gone))
    runs = demo_runs()
    for s, rid in runs:
        d = ROOT / "results/p5/runs" / s / rid
        if d.is_dir():
            files.update(f for f in d.rglob("*") if f.is_file() and keep(f))
    return sorted(files), runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist")
    ap.add_argument("--name", default="fdia-tafl-submission")
    a = ap.parse_args()
    t0 = time.time()
    files, runs = gather()
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{a.name}.zip"

    # the contents manifest cannot record its own digest (it is written, then its zip size and hash are
    # appended), so it describes every other shipped file and names itself as the one exception
    files = [f for f in files if f != ROOT / "results/p8/package_manifest.json"]
    manifest = {str(f.relative_to(ROOT).as_posix()):
                {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size}
                for f in files}
    by_top: dict[str, dict] = {}
    for rel, rec in manifest.items():
        top = rel.split("/")[0] if "/" not in rel else "/".join(rel.split("/")[:2])
        e = by_top.setdefault(top, {"files": 0, "bytes": 0})
        e["files"] += 1
        e["bytes"] += rec["bytes"]

    frozen = json.loads((ROOT / "results/p8/frozen_manifest.json").read_text())
    shipped_frozen = [k for k in manifest if k in frozen["files"]]
    doc = {
        "kind": "P8 package contents manifest",
        "not_this": "this is not the frozen-artifact manifest; results/p8/frozen_manifest.json is that one, "
                    "and it covers the complete P0-P7 tree including artifacts this package omits",
        "package": zip_path.name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "files": len(manifest),
        "files_in_archive": len(manifest) + 1,
        "self_excluded": "results/p8/package_manifest.json is shipped but not listed in contents, because it "
                         "cannot contain its own digest; verify every other file against contents",
        "bytes_uncompressed": sum(v["bytes"] for v in manifest.values()),
        "by_area": dict(sorted(by_top.items(), key=lambda kv: -kv[1]["bytes"])),
        "selection_rule": {
            "included_trees": INCLUDE_TREES, "included_files": sorted(set(INCLUDE_FILES + REQUIRED)),
            "required_files_verified_present": len(REQUIRED),
            "demonstration_runs": {
                "rule": "every method on every scenario at the demonstration cell (K=10, IID, seed 100, "
                        "default attacker fraction), plus the twelve runs the P6 ledgers reference",
                "count": len(runs),
                "runs": [{"set": s, "run_id": r} for s, r in runs]},
            "excluded": EXCLUDED_WITH_REASON},
        "frozen_coverage": {
            "frozen_manifest_files": frozen["frozen"]["files"],
            "frozen_files_shipped": len(shipped_frozen),
            "frozen_files_not_shipped": frozen["frozen"]["files"] - len(shipped_frozen),
            "note": "verify the shipped subset with: python scripts/verify_frozen.py (present-only mode)"},
        "contents": manifest,
    }
    (ROOT / "results/p8/package_manifest.json").write_text(json.dumps(doc, indent=1) + "\n")

    # the contents manifest lives under results/p8, which is itself an included tree: add it exactly once,
    # so the archive carries no duplicate entry
    pm = ROOT / "results/p8/package_manifest.json"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        written = set()
        for f in list(files) + [pm]:
            arc = (Path(a.name) / f.relative_to(ROOT)).as_posix()
            if arc in written:
                continue
            written.add(arc)
            z.write(f, arc)
        assert len(written) == len(z.namelist()), "duplicate entry in the archive"
    size = zip_path.stat().st_size
    doc["zip_bytes"] = size
    doc["zip_sha256"] = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    doc["seconds"] = round(time.time() - t0, 1)
    (ROOT / "results/p8/package_manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
    for k, v in list(doc["by_area"].items())[:12]:
        print(f"  {k:28s} {v['files']:6d} files  {v['bytes'] / 1e6:8.1f} MB")
    print(json.dumps({"zip": str(zip_path.relative_to(ROOT)), "zip_MB": round(size / 1e6, 1),
                      "files": len(manifest),
        "files_in_archive": len(manifest) + 1,
        "self_excluded": "results/p8/package_manifest.json is shipped but not listed in contents, because it "
                         "cannot contain its own digest; verify every other file against contents", "uncompressed_MB": round(doc["bytes_uncompressed"] / 1e6, 1),
                      "demonstration_runs": len(runs), "sha256": doc["zip_sha256"][:16]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
