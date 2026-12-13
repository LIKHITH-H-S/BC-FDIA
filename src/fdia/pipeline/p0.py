"""Phase P0 orchestration: prepare shared data artefacts, then build one run's partition,
attack plan and ground truth. Produces no metrics."""
from __future__ import annotations

import datetime as _dt
import importlib.metadata as _md
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..attacks.client_data import ClientBase, build_client_bases
from ..attacks.eval_sets import EvalSet, build_eval_set, manifest
from ..attacks.ground_truth import build_ground_truth
from ..attacks.injector import AttackSpace
from ..attacks.plan import AttackPlan, build_plan
from ..config import Config, config_hash, dump_config, resolve_num_attackers
from ..data.loader import UniqueDataset, load_unique
from ..data.partition import make_partition
from ..data.preprocess import NominalRanges, derive_ranges, load_ranges, save_ranges
from ..data.split import Split, make_split
from ..io.writer import csv_text, json_text, sha256_text, write_csv, write_json, write_text
from ..seeding import SeedPlan, seed_plan

log = logging.getLogger(__name__)


@dataclass
class Prepared:
    unique: UniqueDataset
    split: Split
    ranges: NominalRanges
    space: AttackSpace
    features_raw: np.ndarray
    eval_sets: dict[str, EvalSet]
    eval_files: dict[str, dict]


@dataclass
class RunArtifacts:
    run_id: str
    run_dir: Path
    seeds: SeedPlan
    partition: dict[str, np.ndarray]
    plan: AttackPlan
    bases: dict[str, ClientBase]
    ground_truth: dict
    prepared: Prepared


def prepare(cfg: Config, root: Path, rederive_ranges: bool = False, write: bool = True) -> Prepared:
    out = root / cfg.run.output_dir
    unique = load_unique(cfg.dataset, root)
    seeds = seed_plan(cfg)
    split = make_split(len(unique.frame), cfg.split, seeds.split)

    ranges_path = root / cfg.scaling.ranges_file
    if rederive_ranges or not ranges_path.exists():
        prov = {"derived_from": "training split", "data_seed": cfg.split.data_seed,
                "split_digest": split.digest(), "rule": "min/max of training split rounded outward [REC]"}
        save_ranges(derive_ranges(unique.frame.loc[split.train, unique.feature_columns], prov), ranges_path)
        log.info("nominal ranges derived from the training split and frozen at %s", ranges_path)
    ranges = load_ranges(ranges_path, unique.feature_columns)
    if ranges.provenance.get("split_digest") not in (None, split.digest()):
        raise ValueError("frozen nominal ranges were derived from a different split")

    space = AttackSpace.build(ranges, cfg.dataset.resolved_attack_features())
    features_raw = unique.features.to_numpy(dtype=float)
    eval_sets = {name: build_eval_set(name, getattr(split, name), features_raw, unique.feature_columns,
                                      space, cfg, seeds.eval_sets) for name in ("val", "test")}
    eval_files: dict[str, dict] = {}
    eval_texts: dict[str, tuple[str, str]] = {}
    for name, es in eval_sets.items():
        rec_txt = csv_text(es.records)
        gt_txt = json_text({"split": name, "wording": cfg.wording, "records": es.ground_truth})
        eval_texts[name] = (rec_txt, gt_txt)
        eval_files[name] = {"manifest_file": f"eval_sets/{name}_manifest.json",
                            "records_file": f"eval_sets/{name}_records.csv",
                            "records_sha256": sha256_text(rec_txt),
                            "ground_truth_file": f"eval_sets/{name}_ground_truth.json",
                            "ground_truth_sha256": sha256_text(gt_txt)}

    if write:
        write_csv(out / "prepared/unique_rows.csv", unique.frame)
        write_json(out / "prepared/dataset_meta.json", {
            **unique.stats, "wording": cfg.wording,
            "fdia_labels_in_source": False,
            "independent_records": len(unique.frame),
            "independent_records_by_split": {k: len(v) for k, v in split.as_dict().items()},
            "dataset_size_note": "Sizes count original records only; derived attacked evaluation copies and "
                                 "labelled/poisoned client copies are not independent samples.",
            "note": "FDIA labels are created only by controlled injection; Fault Type and Failure Risk are metadata.",
            "nominal_ranges_file": cfg.scaling.ranges_file, "nominal_ranges_sha256": ranges.digest(),
            "attack_features": list(space.names)})
        write_json(out / "splits/split.json", {
            "data_seed": cfg.split.data_seed, "sizes": {k: len(v) for k, v in split.as_dict().items()},
            "digest": split.digest(), "rule": "test records never enter client training in any run",
            "indices": split.as_dict()})
        for name, (rec_txt, gt_txt) in eval_texts.items():
            write_text(out / eval_files[name]["records_file"], rec_txt)
            write_text(out / eval_files[name]["ground_truth_file"], gt_txt)
            write_json(out / eval_files[name]["manifest_file"], manifest(eval_sets[name]))
    return Prepared(unique, split, ranges, space, features_raw, eval_sets, eval_files)


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ("numpy", "pandas", "pydantic", "PyYAML", "openpyxl", "scikit-learn"):
        try:
            out[pkg] = _md.version(pkg)
        except _md.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def make_run_id(cfg: Config) -> str:
    tag = cfg.run.scenario or cfg.attack.type
    return f"{tag}_K{cfg.fl.num_clients}_{cfg.partition.mode}_s{cfg.seeds.run_seed}_{config_hash(cfg)[:8]}"


def build_run(cfg: Config, root: Path, prepared: Prepared | None = None, write: bool = True) -> RunArtifacts:
    prepared = prepared or prepare(cfg, root, write=write)
    seeds = seed_plan(cfg)
    k = cfg.fl.num_clients
    parts = make_partition(prepared.split.train, prepared.unique.frame, k, cfg.partition, seeds.partition)
    bases = build_client_bases(parts, prepared.features_raw, prepared.space, cfg, seeds.examples)
    plan = build_plan(cfg, seeds.attack, prepared.space)
    run_id = make_run_id(cfg)
    run_dir = root / cfg.run.output_dir / "runs" / run_id
    gt = build_ground_truth(cfg, run_id, plan, bases, prepared.eval_sets, prepared.eval_files)

    if write:
        files = {}
        files["config.resolved.yaml"] = write_text(run_dir / "config.resolved.yaml", dump_config(cfg))
        meta_key = cfg.partition.dirichlet_key
        files["partition.json"] = write_json(run_dir / "partition.json", {
            "mode": cfg.partition.mode, "num_clients": k, "partition_seed": seeds.partition,
            "clients": [{
                "client_id": cid, "n_base_records": int(len(idx)),
                f"{meta_key}_counts": prepared.unique.frame.loc[idx, meta_key]
                    .fillna(cfg.partition.missing_key_label).value_counts().sort_index().to_dict(),
                "base_row_index": idx.tolist(),
            } for cid, idx in sorted(parts.items())]})
        files["attack_config.json"] = write_json(run_dir / "attack_config.json", {
            "attack": cfg.attack.model_dump(mode="json"),
            "resolved_num_attackers": resolve_num_attackers(cfg.attack, k),
            "attack_features": list(prepared.space.names),
            "note": "attacker identities are recorded only in ground_truth.json"})
        files["ground_truth.json"] = write_json(run_dir / "ground_truth.json", gt)
        write_json(run_dir / "meta.json", {
            "schema_version": cfg.schema_version, "phase": "P0", "run_id": run_id,
            "role": cfg.run.role, "scenario": cfg.run.scenario, "wording": cfg.wording,
            "config_hash": config_hash(cfg), "seeds": seeds.as_dict(),
            "num_clients": k, "rounds": cfg.fl.rounds, "partition": cfg.partition.mode,
            "dataset": prepared.unique.stats, "split_digest": prepared.split.digest(),
            "nominal_ranges_sha256": prepared.ranges.digest(),
            "eval_sets": prepared.eval_files, "files_sha256": files,
            "library_versions": _versions(),
            "metrics": None,
            "note": "P0 output: data, partition, attack plan and ground truth only. No model trained; no metrics.",
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        })
        log.info("run %s written to %s", run_id, run_dir)
    return RunArtifacts(run_id, run_dir, seeds, parts, plan, bases, gt, prepared)
