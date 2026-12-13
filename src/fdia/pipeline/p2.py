"""Phase P2 orchestration: honest-only calibration and trust-logged FL runs (aggregation stays FedAvg)."""
from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..fl.runner import ExperimentRunner, RunResult
from ..trust.calibration import calibrate
from ..trust.observer import TrustObserver
from ..trust.thresholds import load_thresholds
from .p0 import Prepared, make_run_id


def calibration_path(root: Path, cfg: Config, tag: str = "", subdir: str = "calibration") -> Path:
    name = f"K{cfg.fl.num_clients}_{cfg.partition.mode}{('_' + tag) if tag else ''}.json"
    return root / cfg.run.output_dir / subdir / name


def run_calibration(cfg: Config, root: Path, prepared: Prepared, tag: str = "",
                    subdir: str = "calibration") -> tuple[Path, dict]:
    out = calibration_path(root, cfg, tag, subdir)
    return out, calibrate(cfg, root, prepared, out, ExperimentRunner)


def run_trust(cfg: Config, root: Path, prepared: Prepared, write: bool = True) -> tuple[ExperimentRunner, RunResult]:
    if not cfg.trust.calibration_file:
        raise ValueError("trust.calibration_file is required for a P2 trust run (run `fdia calibrate` first)")
    th = load_thresholds(root / cfg.trust.calibration_file, cfg)
    obs = TrustObserver(f"P2_{make_run_id(cfg)}", cfg.trust, th)
    runner = ExperimentRunner(cfg, root, prepared, observers=[obs], phase="p2")
    return runner, runner.run(write=write)
