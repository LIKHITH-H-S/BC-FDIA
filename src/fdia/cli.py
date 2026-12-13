"""Command line for Phase P0.

  python -m fdia prepare   --config config/default.yaml [--rederive-ranges]
  python -m fdia build-run --config config/default.yaml --scenario C_coordinated --seed 100 [--set k=v ...]
  python -m fdia build-scenarios --config config/default.yaml --seed 100
  python -m fdia train     --config config/default.yaml --scenario clean --seed 100 [--set fl.num_clients=20]
  python -m fdia calibrate --tag smoke --set calibration.seeds=[200,201] --set calibration.rounds=10
  python -m fdia trust-run --scenario C_coordinated --seed 100 --set trust.calibration_file=results/calibration/K10_iid.json
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from .config import load_config
from .pipeline.p0 import build_run, prepare

SCENARIOS = ["clean", "A_single", "B_independent", "C_coordinated", "C_sub", "D_on_off", "E_stealthy", "F_majority"]


def _overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs or []:
        key, _, val = p.partition("=")
        out[key] = yaml.safe_load(val)
    return out


def _load(args, scenario: str | None, extra: dict | None = None):
    root = Path(args.root).resolve()
    overlays = []
    if scenario:
        overlays.append(root / "config/scenarios" / f"{scenario}.yaml")
    for ov in args.overlay or []:
        overlays.append(root / ov)
    ov = _overrides(args.set)
    if scenario:
        ov["run.scenario"] = scenario
    if args.seed is not None:
        ov["seeds.run_seed"] = args.seed
    ov.update(extra or {})
    return root, load_config(root / args.config, overlays, ov)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="fdia")
    ap.add_argument("command", choices=["prepare", "build-run", "build-scenarios", "train", "calibrate", "trust-run",
                                       "calibrate-coordination", "m6-run"])
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--root", default=".")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--overlay", action="append", help="extra overlay YAML (e.g. config/scenarios/shifted.yaml)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", action="append", help="dotted override, e.g. fl.num_clients=20")
    ap.add_argument("--rederive-ranges", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for calibration file names (e.g. smoke)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.command == "prepare":
        root, cfg = _load(args, None)
        p = prepare(cfg, root, rederive_ranges=args.rederive_ranges)
        s = p.unique.stats
        print(f"rows {s['original_rows']} -> duplicates removed {s['duplicate_rows_removed']} -> unique {s['unique_rows']}")
        print(f"split train/val/test = {len(p.split.train)}/{len(p.split.val)}/{len(p.split.test)} (digest {p.split.digest()[:12]})")
        print(f"features ({len(s['feature_columns'])}); metadata {s['metadata_columns']}; dropped {s['dropped_columns']}")
        for name, es in p.eval_sets.items():
            print(f"eval set {name}: {len(es.records)} records, {int(es.records.y.sum())} injected")
    elif args.command == "train":
        from .fl.runner import ExperimentRunner
        root, cfg = _load(args, args.scenario or "clean")
        prepared = prepare(cfg, root)
        res = ExperimentRunner(cfg, root, prepared).run()
        last = res.round_history[-1]
        print(f"{res.run_id}: {len(res.round_history)} rounds, final global sha256 {last['global_sha256_after'][:16]}")
        for name in ("validation", "test"):
            b = res.metrics[name]["scopes"]["balanced"]
            print(f"  {name} [balanced scope]: acc {b['accuracy']:.4f} f1 {b['f1']:.4f} mcc {b['mcc']:.4f}")
    elif args.command == "calibrate":
        from .pipeline.p2 import run_calibration
        root, cfg = _load(args, "clean")
        path, doc = run_calibration(cfg, root, prepare(cfg, root), args.tag)
        print(f"calibration written to {path} (seeds {doc['seeds'][0]}..{doc['seeds'][-1]}, {doc['rounds']} rounds)")
        for m, v in doc["methods"].items():
            print(f"  {m}: {v['selected']}")
    elif args.command == "trust-run":
        from .pipeline.p2 import run_trust
        root, cfg = _load(args, args.scenario or "clean")
        runner, res = run_trust(cfg, root, prepare(cfg, root))
        print(f"{res.run_id}: {len(res.round_history)} rounds -> {runner.run_dir / 'trust'}")
    elif args.command == "calibrate-coordination":
        from .pipeline.p3 import run_coordination_calibration
        root, cfg = _load(args, "clean")
        path, doc = run_coordination_calibration(cfg, root, prepare(cfg, root), args.tag)
        print(f"coordination calibration -> {path}: theta_rho={doc['density']['selected']} "
              f"pi={doc['persistence']['selected']:.4f}")
    elif args.command == "m6-run":
        from .pipeline.p3 import run_m6
        root, cfg = _load(args, args.scenario or "clean")
        runner, res = run_m6(cfg, root, prepare(cfg, root))
        print(f"{res.run_id}: {len(res.round_history)} rounds -> {runner.run_dir / 'coordination'}")
    elif args.command == "build-run":
        root, cfg = _load(args, args.scenario)
        art = build_run(cfg, root)
        mal = [c["client_id"] for c in art.ground_truth["clients"] if c["is_malicious"]]
        print(f"{art.run_id}: {len(mal)} malicious of {cfg.fl.num_clients} -> {art.run_dir}")
    else:
        root, cfg0 = _load(args, None)
        prepared = prepare(cfg0, root)
        for sc in SCENARIOS:
            for mode in ("iid", "non_iid"):
                ks = [5, 10] if sc == "F_majority" else [cfg0.fl.num_clients]
                for k in ks:
                    _, cfg = _load(args, sc, {"partition.mode": mode, "fl.num_clients": k})
                    art = build_run(cfg, root, prepared)
                    n = sum(c["is_malicious"] for c in art.ground_truth["clients"])
                    print(f"{art.run_id}: {n} malicious of {k}")


if __name__ == "__main__":
    main()
