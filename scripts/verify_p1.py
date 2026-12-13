"""P1 verification: four clean full-length runs plus a byte-level reproducibility comparison.

Usage:  PYTHONPATH=src python scripts/verify_p1.py
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdia.config import load_config            # noqa: E402
from fdia.fl.runner import ExperimentRunner    # noqa: E402
from fdia.pipeline.p0 import prepare           # noqa: E402

RUNS = [("K10 IID", {}), ("K10 non-IID", {"partition.mode": "non_iid"}),
        ("K5 IID", {"fl.num_clients": 5}), ("K20 IID", {"fl.num_clients": 20})]
KEYS = ["accuracy", "precision", "recall", "specificity", "f1", "fpr", "fnr", "balanced_accuracy", "mcc", "roc_auc"]


def cfg(ov, out=None):
    o = {"run.scenario": "clean", "seeds.run_seed": 100, **ov}
    if out:
        o["run.output_dir"] = out
    return load_config(ROOT / "config/default.yaml", [ROOT / "config/scenarios/clean.yaml"], o)


def digest_dir(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name not in ("meta.json", "timings.json")}


def main():
    prepared = prepare(cfg({}), ROOT)
    summary = []
    for label, ov in RUNS:
        run = ExperimentRunner(cfg(ov), ROOT, prepared)
        res = run.run()
        meta = json.loads((run.run_dir / "meta.json").read_text())
        row = {"label": label, "run_id": res.run_id, "rounds": len(res.round_history),
               "final_global_sha256": meta["final_global_model_sha256"], "components": meta["components"]}
        for name in ("validation", "test"):
            m = res.metrics[name]
            row[name] = {"family": m["metric_family"],
                         **{s: {"confusion": m["scopes"][s]["confusion"], **{k: m["scopes"][s][k] for k in KEYS}}
                            for s in ("balanced", "full", "original")},
                         "per_primitive": m["per_primitive_derived_copies"]}
        summary.append(row)
        print(f"{label:12s} {res.run_id}  rounds={row['rounds']}  sha256={row['final_global_sha256'][:16]}")

    tmp = ROOT / "results/_repro_check"
    hashes = []
    for _ in range(2):
        shutil.rmtree(tmp, ignore_errors=True)
        run = ExperimentRunner(cfg({}, str(tmp)), ROOT, prepared)
        run.run()
        hashes.append(digest_dir(run.run_dir))
    shutil.rmtree(tmp)
    same = hashes[0] == hashes[1]
    print(f"reproducibility: {len(hashes[0])} files compared, identical={same}")
    (ROOT / "results/p1/verification_summary.json").write_text(
        json.dumps({"runs": summary, "reproducibility": {"files_compared": len(hashes[0]), "identical": same,
                                                          "excluded": ["meta.json (created_at)", "timings.json"]}},
                   indent=2) + "\n")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
