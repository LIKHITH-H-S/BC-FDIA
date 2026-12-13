"""ExperimentRunner for Phase P1 (method M1, standard FedAvg).

Wires P0 artefacts (split, partition, client data assembly, eval sets) to the FL engine, runs the
configured rounds, evaluates the global model and persists the full round history.
Ground truth is written for evaluation only and never passed to the server or aggregator.
"""
from __future__ import annotations

import datetime as _dt
import importlib.metadata as _md
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..attacks.client_data import build_client_bases, build_client_round
from ..attacks.ground_truth import build_ground_truth
from ..attacks.plan import build_plan
from ..config import Config, config_hash, dump_config
from ..data.partition import make_partition
from ..eval.record_level import evaluate_eval_set, quick_scores
from ..io.writer import write_json, write_text
from ..pipeline.p0 import Prepared, make_run_id, prepare
from ..seeding import seed_plan
from .aggregation import FedAvgAggregator
from .client import Client, LocalTrainer, TrainSettings
from .model import GlobalModel, build_model, configure_determinism, flatten, state_sha256, tensor_sha256
from .server import FederatedServer

log = logging.getLogger(__name__)


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    final_state: dict
    round_history: list[dict]
    metrics: dict = field(default_factory=dict)


PHASE_PREFIX = {"p5": "P5", "p1": "M1", "p2": "P2", "p3": "P3", "calibration": "CAL", "validation": "VAL",
                # P9 demonstration/inference path: always run with write=False, so no directory is created
                # and no stored artifact exists under this prefix. Added for identity only; the prefixes of
                # every earlier phase, and therefore every stored run id, are unchanged.
                "p9_demo": "DEMO"}


def p1_run_id(cfg: Config) -> str:
    return f"M1_{make_run_id(cfg)}"


class ExperimentRunner:
    def __init__(self, cfg: Config, root: Path, prepared: Prepared | None = None, observers: list | None = None,
                 phase: str = "p1", decider=None):
        if cfg.fl.aggregation != "fedavg":
            raise ValueError("P1 implements only standard FedAvg (M1)")
        self.cfg, self.root = cfg, root
        self.prepared = prepared or prepare(cfg, root, write=False)
        self.seeds = seed_plan(cfg)
        self.threshold = cfg.evaluation.decision_threshold
        p = self.prepared
        k = cfg.fl.num_clients
        self.partition = make_partition(p.split.train, p.unique.frame, k, cfg.partition, self.seeds.partition)
        self.bases = build_client_bases(self.partition, p.features_raw, p.space, cfg, self.seeds.examples)
        self._plan = build_plan(cfg, self.seeds.attack, p.space)     # used only to assemble client data
        trainer = TrainSettings(cfg.fl.local_epochs, cfg.fl.learning_rate, cfg.fl.batch_size)
        self.clients = [Client(cid, b.index, self._provider(cid), LocalTrainer(trainer))
                        for cid, b in sorted(self.bases.items())]
        # Test records are loaded/scored only in test-role runs (audit: calibration, GNN and validation runs
        # never touch the test set).
        self.uses_test_set = cfg.run.role in ("test", "shifted_test")
        self.observers = list(observers or [])    # read-only round observers (P2 trust); cannot change FedAvg
        # Voltage-based trust reads each client's own local training records, so an observer that asks for
        # the client data provider is given it here, once the clients exist. Observers that do not ask are
        # untouched and still see only the updates the server received.
        measurement_counts = {cid: int(len(b.base_idx)) for cid, b in self.bases.items()}
        for o in self.observers:
            if hasattr(o, "bind_client_data"):
                o.bind_client_data(self.client_round_data, self.prepared.ranges, measurement_counts)
        self.phase = phase
        self.decider = decider              # P5: scores of round r decide the aggregation of round r
        self.run_id = f"{PHASE_PREFIX[phase]}_{make_run_id(cfg)}"
        self.run_dir = root / cfg.run.output_dir / phase / self.run_id

    def _provider(self, cid: str):
        p, cfg, base = self.prepared, self.cfg, self.bases[cid]

        def provide(r: int):
            data, _prov = build_client_round(base, r, self._plan, p.space, p.ranges, cfg, self.seeds.attack)
            return data                                      # provenance never leaves the attack module
        return provide

    def client_round_data(self, client_id: str, r: int):
        """The records one client trains on in round r, rebuilt from its own base and the same seeds.

        The assembly is deterministic in (attack seed, client index, round), so this returns exactly the
        data that client trains on, including its own injected records when it is attacking. No other
        client's data, and no global, validation or test data, is touched.
        """
        if client_id not in self.bases:
            raise KeyError(f"unknown client {client_id}")
        return self._provider(client_id)(r)

    def _global_train_loss(self, model, r: int) -> float:
        tot, n = 0.0, 0
        with torch.no_grad():
            for c in self.clients:
                d = c.dataset(r)
                X = torch.from_numpy(np.ascontiguousarray(d.X)); y = torch.from_numpy(d.y.astype(np.float32))
                tot += float(nn.functional.binary_cross_entropy_with_logits(model(X), y, reduction="sum"))
                n += len(y)
        return tot / n

    def run(self, write: bool = True) -> RunResult:
        cfg, p = self.cfg, self.prepared
        configure_determinism(cfg.fl.torch_threads)
        feats = p.unique.feature_columns
        gm = GlobalModel(build_model(len(feats), cfg.fl.hidden_layers, self.seeds.init))
        server = FederatedServer(gm, FedAvgAggregator(cfg.fl.missing_client_policy), [c.client_id for c in self.clients],
                                 decider=self.decider)
        n_params = gm.parameter_count()
        out = self.run_dir
        if write:
            self._save_model(out / "models/global_round_000.pt", gm.state(), 0)
        history, timings = [], []
        for r in range(1, cfg.fl.rounds + 1):
            st = server.run_round(r, self.clients, self.seeds.train,
                                  pre_aggregation=[o.on_round_state for o in self.observers])
            g_delta = flatten(st.global_after) - flatten(st.global_before)
            clients = []
            for u in st.updates:
                upd_file = f"updates/round_{r:03d}/{u.client_id}.pt"
                if write and cfg.fl.save_updates:
                    _save(out / upd_file, {"run_id": self.run_id, "round": r, "client_id": u.client_id,
                                           "n_samples": u.n_samples, "delta": u.delta})
                clients.append({
                    "client_id": u.client_id, "n_k": u.n_samples,
                    "fedavg_weight": None if self.decider else st.aggregation.weights[u.client_id],
                    "aggregation_weight": st.aggregation.weights[u.client_id],
                    "local_loss_before": u.local_loss_before, "local_loss_after": u.local_loss_after,
                    "local_epochs": u.local_epochs, "update_norm": float(u.delta.norm()),
                    "model_norm": float(flatten(u.state).norm()), "parameter_count": n_params,
                    "update_file": upd_file if cfg.fl.save_updates else None,
                    "update_sha256": tensor_sha256(u.delta)})
            model_file = f"models/global_round_{r:03d}.pt"
            if write and cfg.fl.save_global_models:
                self._save_model(out / model_file, st.global_after, r)
            history.append({
                "round": r, "aggregation": self.decider.spec.name if self.decider else "fedavg",
                "fallback_previous_model": bool(st.decision.fallback) if st.decision is not None else False,
                "participants": st.aggregation.participants,
                "missing_clients": st.aggregation.missing,
                "global_sha256_before": state_sha256(st.global_before),
                "global_sha256_after": state_sha256(st.global_after),
                "global_model_file": model_file if cfg.fl.save_global_models else None,
                "global_update_norm": float(g_delta.norm()),
                "global_train_loss": self._global_train_loss(gm.module, r),
                "validation": quick_scores(gm.module, p.eval_sets["val"], p.ranges, feats, self.threshold),
                "test": quick_scores(gm.module, p.eval_sets["test"], p.ranges, feats, self.threshold)
                if self.uses_test_set else None,
                "clients": clients})
            timings.append({"round": r, "round_seconds": st.seconds,
                            "client_training_seconds": {u.client_id: u.training_seconds for u in st.updates}})
            log.info("round %d: global train loss %.4f", r, history[-1]["global_train_loss"])

        final = gm.state()
        metrics = {}
        family = "clean_classifier_metrics" if cfg.attack.type == "none" else "record_level_metrics_with_attackers"
        for name, key in (("val", "validation"), ("test", "test")):
            if name == "test" and not self.uses_test_set:
                continue
            metrics[key] = {
                "metric_family": family,
                "note": ("Record-level classifier quality of the final global model from a run with no malicious "
                         "clients. These are not FDIA attack-detection metrics under adversarial clients."
                         if family == "clean_classifier_metrics" else
                         "Record-level metrics from a run with malicious clients (attack analysis begins in P2)."),
                "wording": cfg.wording, "method": "M1", "model_round": cfg.fl.rounds,
                "global_model_sha256": state_sha256(final),
                **evaluate_eval_set(gm.module, p.eval_sets[name], p.ranges, feats, self.threshold)}
        if write:
            self._write(history, timings, metrics, final, n_params)
        return RunResult(self.run_id, out, final, history, metrics)

    def observer_files(self) -> dict:
        files = {}
        for obs in self.observers:
            files.update(obs.write(self.run_dir))
        return files

    def _save_model(self, path: Path, state, r: int) -> None:
        _save(path, {"run_id": self.run_id, "round": r, "state_dict": state})

    def _write(self, history, timings, metrics, final, n_params) -> None:
        cfg, p, out = self.cfg, self.prepared, self.run_dir
        write_text(out / "config.resolved.yaml", dump_config(cfg))
        write_json(out / "split_manifest.json", {
            "split_digest": p.split.digest(),
            "sizes": {"train": len(p.split.train), "val": len(p.split.val), "test": len(p.split.test)},
            "split_file": "results/splits/split.json", "nominal_ranges_sha256": p.ranges.digest(),
            "eval_sets": p.eval_files,
            "rule": "only the 700 original training records (and copies derived from them) enter client training"})
        write_json(out / "client_partitions.json", {
            "mode": cfg.partition.mode, "num_clients": cfg.fl.num_clients, "partition_seed": self.seeds.partition,
            "clients": [{"client_id": cid, "n_original_records": int(len(b.base_idx)),
                         "n_labelled_examples": int(len(b.example_source_idx)),
                         "n_k": int(len(b.base_idx) + len(b.example_source_idx)),
                         "base_row_index": b.base_idx.tolist()} for cid, b in sorted(self.bases.items())]})
        write_json(out / "round_history.json", {"run_id": self.run_id, "method": "M1", "rounds": history})
        write_json(out / "timings.json", {"run_id": self.run_id, "note": "wall-clock; not reproducible by nature",
                                          "rounds": timings})
        write_json(out / "metrics/validation.json", metrics["validation"])
        if "test" in metrics:
            write_json(out / "metrics/test.json", metrics["test"])
        gt = build_ground_truth(cfg, self.run_id, self._plan, self.bases, p.eval_sets, p.eval_files)
        write_json(out / "ground_truth.json", gt)
        trust_files = self.observer_files()
        if trust_files:                                   # evaluation step: reads ground truth AFTER the run
            from ..eval.client_level import evaluate_trust
            hist = {m: h for o in self.observers for m, h in o.histories.items()}
            if hist:
                write_json(out / "trust_eval.json", evaluate_trust(gt, hist))
            for o in self.observers:
                if getattr(o, "is_coordination", False):
                    from ..eval.coordination_level import evaluate_coordination
                    write_json(out / "coordination_eval.json", evaluate_coordination(gt, o.coordination_rounds))
        write_json(out / "meta.json", {
            "schema_version": cfg.schema_version, "run_id": self.run_id, "method": "M1" if not self.observers
            else "M1 aggregation with trust methods logged",
            "role": cfg.run.role, "scenario": cfg.run.scenario, "wording": cfg.wording,
            "config_hash": config_hash(cfg), "seeds": self.seeds.as_dict(),
            "num_clients": cfg.fl.num_clients, "rounds": cfg.fl.rounds, "partition": cfg.partition.mode,
            "model": {"architecture": f"{len(p.unique.feature_columns)} -> 32 -> 16 -> 1 (ReLU, sigmoid)",
                      "parameter_count": n_params,
                      "parameter_layout": [[k, list(v.shape)] for k, v in final.items()],
                      "optimizer": "adam", "learning_rate": cfg.fl.learning_rate, "batch_size": cfg.fl.batch_size,
                      "local_epochs": cfg.fl.local_epochs, "loss": "binary cross-entropy (with logits)"},
            "phase": self.phase.upper(),
            "components": {"aggregation": "fedavg",
                           "trust": ("logged_only:" + ",".join(m for o in self.observers for m in o.histories))
                           if self.observers else False,
                           "coordination": "logged_only:M6" if any(getattr(o, "is_coordination", False)
                                                                   for o in self.observers) else False,
                           "gnn": False, "blockchain": False},
            "trust_files_sha256": trust_files or None,
            "calibration_file": next((o.th.source for o in self.observers if o.th), None),
            "final_global_model_sha256": state_sha256(final),
            "determinism": {"device": "cpu", "torch_threads": cfg.fl.torch_threads,
                            "deterministic_algorithms": True},
            "library_versions": {k: _md.version(k) for k in ("torch", "numpy", "pandas", "scikit-learn", "pydantic")},
            "ground_truth_file": "ground_truth.json (evaluation only)",
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        })
