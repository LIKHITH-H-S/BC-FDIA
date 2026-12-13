"""Build the P8 frozen-artifact manifest: a SHA-256 record of the complete pre-existing P0-P7 artifact tree.

The manifest exists to prove that P8 validation (and anything after it) does not silently alter a prior result.
It covers the WHOLE frozen tree, including artifacts that the distributable package deliberately leaves out, so
the record is complete even where the shipped copy is a subset.

This is NOT the package contents manifest: `scripts/package_p8.py` writes that one (what the submission zip
actually carries). The two are kept separate on purpose.

Writing: this script only ever writes under results/p8/. It opens every frozen artifact read-only.

Usage: PYTHONPATH=src python scripts/freeze_manifest.py [--out results/p8/frozen_manifest.json] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The frozen experimental tree, phase by phase. Everything here is an output of an approved earlier phase.
FROZEN = {
    "P0 data preparation": ["results/prepared", "results/splits", "results/eval_sets", "results/runs"],
    "P1 federated core": ["results/p1"],
    "P2 trust layer": ["results/p2"],
    "P3 coordination": ["results/p3"],
    "P4 GNN": ["results/p4"],
    "P5 integrated matrix": ["results/p5"],
    "P6 ledger": ["results/p6"],
    "calibration (P2-P5)": ["results/calibration"],
}
# Source and documentation that P8 may legitimately change; recorded separately, never as frozen.
MUTABLE = ["src", "tests", "scripts", "config", "dashboard/src", "dashboard/scripts", "docs", "README.md",
           "requirements.txt", "requirements-api.txt", "dashboard/package.json", "dashboard/vite.config.js"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", "node_modules", "dist", ".git", ".venv", "venv"}


def iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts):
            yield p


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(paths: list[str]) -> tuple[dict, dict]:
    files, missing = {}, []
    for rel in paths:
        base = ROOT / rel
        if not base.exists():
            missing.append(rel)
            continue
        for f in (iter_files(base) if base.is_dir() else [base]):
            files[str(f.relative_to(ROOT).as_posix())] = {"sha256": digest(f), "bytes": f.stat().st_size}
    roll = {"files": len(files), "bytes": sum(v["bytes"] for v in files.values()),
            "tree_sha256": hashlib.sha256(
                "".join(f"{k}:{v['sha256']}\n" for k, v in sorted(files.items())).encode()).hexdigest()}
    if missing:
        roll["missing_paths"] = missing
    return files, roll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/p8/frozen_manifest.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists() and not a.force:
        print(f"{a.out} already exists; pass --force to rebuild (the baseline is meant to be written once)")
        return 1
    t0 = time.time()
    phases, all_files = {}, {}
    for phase, paths in FROZEN.items():
        files, roll = collect(paths)
        phases[phase] = {"paths": paths, **roll}
        all_files.update(files)
        print(f"  {phase:26s} {roll['files']:6d} files  {roll['bytes'] / 1e6:9.1f} MB  "
              f"tree {roll['tree_sha256'][:12]}", flush=True)
    mutable_files, mutable_roll = collect(MUTABLE)
    overall = hashlib.sha256(
        "".join(f"{k}:{v['sha256']}\n" for k, v in sorted(all_files.items())).encode()).hexdigest()
    doc = {
        "kind": "P8 frozen-artifact baseline manifest",
        "purpose": "prove that P0-P7 experimental artifacts are not altered by P8 or later work",
        "not_this": "this is not the package contents manifest; scripts/package_p8.py writes that one",
        "covers": "the complete frozen tree, including artifacts the distributable package omits",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(), "platform": platform.platform(),
        "frozen": {"phases": phases, "files": len(all_files),
                   "bytes": sum(v["bytes"] for v in all_files.values()), "tree_sha256": overall},
        "mutable_reference": {"note": "source, tests, scripts, config and documentation may legitimately change "
                                      "in P8; recorded for provenance only, never checked as frozen",
                              "paths": MUTABLE, **mutable_roll, "files_detail_omitted": True},
        "seconds": round(time.time() - t0, 1),
        "files": all_files,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"frozen: {doc['frozen']['files']} files, {doc['frozen']['bytes'] / 1e6:.1f} MB, "
          f"tree {overall[:16]} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
