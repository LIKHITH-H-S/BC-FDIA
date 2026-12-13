"""P2 verification: smoke honest-only calibration, trust-logged runs (clean + attacks), reproducibility.

Usage:  PYTHONPATH=src python scripts/verify_p2.py
The calibration here is a SMOKE calibration (4 seeds), not the final 20-seed calibration of the matrix.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdia.config import load_config                   # noqa: E402
from fdia.pipeline.p0 import prepare                  # noqa: E402
from fdia.pipeline.p2 import run_calibration, run_trust  # noqa: E402

SCENARIOS = ["clean", "A_single", "B_independent", "C_coordinated", "D_on_off", "E_stealthy", "F_majority"]


def cfg(scenario, **ov):
    o = {"run.scenario": scenario, "seeds.run_seed": 100, **ov}
    return load_config(ROOT / "config/default.yaml", [ROOT / f"config/scenarios/{scenario}.yaml"], o)


def digest(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name not in ("meta.json", "timings.json")}


def main():
    base = cfg("clean", **{"calibration.seeds": [200, 201, 202, 203]})
    prepared = prepare(base, ROOT)
    cal_path, cal = run_calibration(base, ROOT, prepared, "smoke")
    print(f"calibration (smoke, seeds 200-203, {cal['rounds']} rounds): {cal_path.relative_to(ROOT)}")
    for m, v in cal["methods"].items():
        print(f"  {m}: " + ", ".join(f"{k}={x:.4f}" for k, x in v["selected"].items()))
    rel = str(cal_path.relative_to(ROOT))
    summary = {"calibration_file": rel, "calibration": cal, "runs": []}
    for sc in SCENARIOS:
        runner, res = run_trust(cfg(sc, **{"trust.calibration_file": rel}), ROOT, prepared)
        ev = json.loads((runner.run_dir / "trust_eval.json").read_text())
        examples = {}
        for m in ("M2", "M3", "M4", "M5"):
            doc = json.loads((runner.run_dir / f"trust/{m}.json").read_text())
            pick = {e["round"]: e for e in doc["rounds"]}
            chosen = (ev["attackers"][:1] or []) + ["c00" if "c00" not in ev["attackers"] else "c01"]
            examples[m] = {r: [c for c in pick[r]["clients"] if c["client_id"] in chosen] for r in (1, 10, 30)}
        summary["runs"].append({"scenario": sc, "run_id": res.run_id, "trust_dir": str((runner.run_dir / "trust").relative_to(ROOT)),
                                "final_global_sha256": res.round_history[-1]["global_sha256_after"],
                                "attackers": ev["attackers"], "trust_eval": ev["methods"], "examples": examples})
        line = []
        for m, v in ev["methods"].items():
            ex = v.get("exclusion_vs_identity")
            line.append(f"{m}: auc={v['roc_auc_identity']:.3f}" if v["roc_auc_identity"] is not None else f"{m}: auc=n/a")
            if ex:
                line[-1] += f" excl tp/fp={ex['confusion']['tp']}/{ex['confusion']['fp']}"
        print(f"{sc:14s} {res.run_id}  " + " | ".join(line))

    tmp = ROOT / "results/_repro_p2"
    hashes = []
    for _ in range(2):
        shutil.rmtree(tmp, ignore_errors=True)
        runner, _ = run_trust(cfg("C_coordinated", **{"trust.calibration_file": rel, "run.output_dir": str(tmp)}), ROOT, prepared)
        hashes.append(digest(runner.run_dir))
    shutil.rmtree(tmp)
    same = hashes[0] == hashes[1]
    print(f"reproducibility: {len(hashes[0])} files compared (incl. {sum(k.startswith('trust/') for k in hashes[0])} trust files), identical={same}")
    summary["reproducibility"] = {"files_compared": len(hashes[0]), "identical": same}
    (ROOT / "results/p2/verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
