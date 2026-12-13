"""Verify the frozen P0-P7 artifacts against the P8 baseline manifest.

Reports, per phase: files checked, files changed, files missing, files added, and whether the phase's tree
hash still matches. Exit code 0 only when every phase matches.

`--present-only` (the default for a distributable package, where some frozen artifacts are deliberately not
shipped) verifies every manifest entry that exists on disk and lists the rest as `not_shipped` rather than
`missing`. Pass `--complete` to require the whole frozen tree.

Usage: PYTHONPATH=src python scripts/verify_frozen.py [--manifest results/p8/frozen_manifest.json]
                                                      [--complete] [--json results/p8/frozen_verification.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_manifest import FROZEN, SKIP_DIRS, digest, iter_files   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/p8/frozen_manifest.json")
    ap.add_argument("--json", default="results/p8/frozen_verification.json")
    ap.add_argument("--complete", action="store_true",
                    help="require every manifest entry to be present (default: verify what is present)")
    a = ap.parse_args()
    man = json.loads((ROOT / a.manifest).read_text())
    entries = man["files"]
    t0 = time.time()

    changed, missing, checked = [], [], 0
    for rel, rec in sorted(entries.items()):
        p = ROOT / rel
        if not p.is_file():
            missing.append(rel)
            continue
        checked += 1
        if digest(p) != rec["sha256"]:
            changed.append({"path": rel, "expected_sha256": rec["sha256"], "actual_sha256": digest(p),
                            "expected_bytes": rec["bytes"], "actual_bytes": p.stat().st_size})

    # files that appeared inside a frozen path and are not in the manifest
    added = []
    for phase, paths in FROZEN.items():
        for rel in paths:
            base = ROOT / rel
            if not base.exists():
                continue
            for f in (iter_files(base) if base.is_dir() else [base]):
                k = str(f.relative_to(ROOT).as_posix())
                if k not in entries:
                    added.append(k)

    per_phase = {}
    for phase, meta in man["frozen"]["phases"].items():
        pref = tuple(meta["paths"])
        ph_entries = [k for k in entries if k.startswith(pref)]
        ph_changed = [c["path"] for c in changed if c["path"].startswith(pref)]
        ph_missing = [m for m in missing if m.startswith(pref)]
        ph_added = [x for x in added if x.startswith(pref)]
        present = [k for k in ph_entries if (ROOT / k).is_file()]
        tree = hashlib.sha256("".join(f"{k}:{entries[k]['sha256']}\n" for k in sorted(ph_entries)).encode()) \
            .hexdigest()
        live = hashlib.sha256("".join(f"{k}:{digest(ROOT / k)}\n" for k in sorted(present)).encode()).hexdigest()
        full = hashlib.sha256("".join(f"{k}:{digest(ROOT / k)}\n"
                                      for k in sorted(ph_entries) if (ROOT / k).is_file()).encode()).hexdigest()
        per_phase[phase] = {
            "manifest_files": len(ph_entries), "present": len(present), "verified": len(present) - len(ph_changed),
            "changed": ph_changed, "not_present": ph_missing, "added": ph_added,
            "manifest_tree_sha256": tree,
            "tree_sha256_of_present_files": live,
            "complete_tree_matches": (len(present) == len(ph_entries) and not ph_changed and tree == full),
            "status": "OK" if not ph_changed and not ph_added and
                      (not ph_missing or not a.complete) else "MISMATCH",
        }

    ok = not changed and not added and (not missing or not a.complete)
    doc = {"kind": "P8 frozen-artifact verification", "manifest": a.manifest,
           "mode": "complete tree" if a.complete else "verify what is present (package-friendly)",
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "manifest_files": len(entries), "files_present": checked,
           "files_verified_identical": checked - len(changed),
           "files_changed": changed,
           "files_not_present": (missing if a.complete else []),
           "files_not_shipped": ([] if a.complete else missing),
           "files_added_inside_a_frozen_path": added,
           "per_phase": per_phase, "verdict": "OK" if ok else "MISMATCH",
           "seconds": round(time.time() - t0, 1)}
    (ROOT / a.json).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.json).write_text(json.dumps(doc, indent=1) + "\n")
    for phase, r in per_phase.items():
        print(f"  {r['status']:9s} {phase:26s} {r['verified']}/{r['present']} verified, "
              f"{len(r['changed'])} changed, {len(r['not_present'])} not present, {len(r['added'])} added")
    print(json.dumps({k: doc[k] for k in ("verdict", "manifest_files", "files_present",
                                          "files_verified_identical")}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
