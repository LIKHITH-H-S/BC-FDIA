"""Offline GNN training, validation-only threshold selection, and node-level metrics (approved spec Area 6).

Training: Adam (lr 0.01, weight decay 5e-4), up to 300 epochs, mini-batches of 32 graphs in an order drawn from
the GNN seed, class-weighted cross-entropy (w_c = N / (2 N_c) over training nodes), early stopping on validation
loss (same weighted loss) with patience 20, best-validation weights kept.
Threshold: over validation nodes, choose p_thr maximising F1 subject to FPR <= max_fpr; candidates are the distinct
validation probabilities; ties -> higher threshold. If no candidate meets the FPR limit, p_thr = the smallest value
above every honest validation probability (FPR = 0) and `constraint_met` is false.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import Batch, Data

from ..seeding import rng
from .features import variant_features
from .model import build_gcn
from .scaler import FeatureScaler


def to_data(samples: list[dict], variant: str, scaler: FeatureScaler) -> list[Data]:
    out = []
    for s in samples:
        d = Data(x=torch.from_numpy(scaler.transform(variant_features(s["x"], variant))),
                 edge_index=torch.from_numpy(s["edge_index"]), edge_weight=torch.from_numpy(s["edge_weight"]),
                 y=torch.from_numpy(np.asarray(s["y"], dtype=np.int64)))
        out.append(d)
    return out


def _loss(model, batch, weights, train: bool):
    model.train(train)
    logits = model(batch.x, batch.edge_index, batch.edge_weight)
    return torch.nn.functional.cross_entropy(logits, batch.y, weight=weights)


def train_gnn(train_s: list[dict], val_s: list[dict], variant: str | None, cfg, seed: int,
              provenance: dict, in_features: int = 12):
    X = np.vstack([variant_features(s["x"], variant) for s in train_s])
    scaler = FeatureScaler.fit(X, {**provenance, "split": "train", "variant": variant})
    tr, va = to_data(train_s, variant, scaler), to_data(val_s, variant, scaler)
    y = torch.cat([d.y for d in tr])
    n, n1 = len(y), int(y.sum())
    weights = torch.tensor([n / (2 * (n - n1)), n / (2 * n1)], dtype=torch.float32)
    model = build_gcn(seed, in_features=in_features, hidden=cfg.hidden, classes=2, dropout=cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    vb = Batch.from_data_list(va)
    best, best_state, wait, curve = math.inf, None, 0, []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)                                    # dropout masks
        for epoch in range(cfg.max_epochs):
            order = rng(seed, 7, epoch).permutation(len(tr))
            tl = 0.0
            for s0 in range(0, len(order), cfg.batch_graphs):
                b = Batch.from_data_list([tr[i] for i in order[s0:s0 + cfg.batch_graphs]])
                opt.zero_grad()
                loss = _loss(model, b, weights, True)
                loss.backward()
                opt.step()
                tl += float(loss) * b.num_graphs
            with torch.no_grad():
                vl = float(_loss(model, vb, weights, False))
            curve.append({"epoch": epoch + 1, "train_loss": tl / len(tr), "val_loss": vl})
            if vl < best - 1e-12:
                best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, curve, {"class_weights": weights.tolist(), "train_nodes": n, "train_malicious": n1,
                                  "best_val_loss": best, "epochs_run": len(curve),
                                  "best_epoch": min(curve, key=lambda c: c["val_loss"])["epoch"]}


def predict(model, samples: list[dict], variant: str, scaler: FeatureScaler) -> list[np.ndarray]:
    out = []
    for d in to_data(samples, variant, scaler):
        out.append(model.proba(d.x, d.edge_index, d.edge_weight).numpy())
    return out


def select_threshold(p: np.ndarray, y: np.ndarray, max_fpr: float) -> dict:
    best = None
    for t in np.unique(p):
        pred = p >= t
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
        fpr = fp / (fp + tn) if fp + tn else 0.0
        if fpr > max_fpr:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        key = (f1, float(t))
        if best is None or key > best[0]:
            best = (key, {"p_thr": float(t), "f1": f1, "fpr": fpr, "precision": prec, "recall": rec})
    if best is None:
        t = float(np.nextafter(p[y == 0].max(), 1.0))
        return {"p_thr": t, "f1": 0.0, "fpr": 0.0, "precision": 0.0, "recall": 0.0, "constraint_met": False}
    return {**best[1], "constraint_met": True}


def node_metrics(p: np.ndarray, y: np.ndarray, p_thr: float) -> dict:
    p, y = np.asarray(p), np.asarray(y).astype(int)
    pred = p >= p_thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    two = len(np.unique(y)) == 2
    return {"nodes": int(y.size), "malicious": int(y.sum()), "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": prec, "recall": rec,
            "f1": (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if prec is not None and rec is not None else None),
            "fpr": fp / (fp + tn) if fp + tn else None,
            "roc_auc": float(roc_auc_score(y, p)) if two else None,
            "pr_auc": float(average_precision_score(y, p)) if two else None,
            "mean_p_honest": float(p[y == 0].mean()) if (y == 0).any() else None,
            "mean_p_malicious": float(p[y == 1].mean()) if (y == 1).any() else None}
