"""P4 audits on the saved artifacts: reproducibility, leakage, threshold provenance, M7/M8 feature checks."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fdia.config import load_config                                    # noqa: E402
from fdia.fl.model import configure_determinism                         # noqa: E402
from fdia.gnn.features import variant_features                          # noqa: E402
from fdia.gnn.train import predict, select_threshold, train_gnn         # noqa: E402
from fdia.pipeline.p4 import load_models                                 # noqa: E402
from fdia.seeding import seed_plan                                       # noqa: E402

G, D = ROOT / "results/p4/gnn", ROOT / "results/p4/data"
base = load_config(ROOT / "config/default.yaml")
tr, va = torch.load(D / "train.pt", weights_only=False), torch.load(D / "val.pt", weights_only=False)
te = torch.load(D / "test_with_predictions.pt", weights_only=False)
sh = torch.load(D / "shifted_with_predictions.pt", weights_only=False)
models = load_models(G)
rep = {}
seeds = {k: sorted({s["seed"] for s in v}) for k, v in (("train", tr), ("val", va), ("test", te), ("shifted", sh))}
rep["seed_sets"] = seeds
rep["seed_overlap"] = {f"{a}&{b}": sorted(set(seeds[a]) & set(seeds[b])) for a in seeds for b in seeds if a < b}
rep["no_test_seed_in_training"] = not (set(seeds["train"]) & (set(seeds["test"]) | set(seeds["shifted"])))
rep["roles"] = {k: sorted({s["split"] for s in v}) for k, v in (("train", tr), ("val", va), ("test", te), ("shifted", sh))}
for v in ("M7", "M8"):
    sc = models[v][1]
    X = np.vstack([variant_features(s["x"], v) for s in tr])
    th = json.loads((G / v / "threshold.json").read_text())
    pv = np.concatenate(predict(models[v][0], va, v, sc)); yv = np.concatenate([s["y"] for s in va])
    re_th = select_threshold(pv, yv, base.gnn.p_thr_max_fpr)
    configure_determinism(1)
    m2, s2, curve2, _ = train_gnn(tr, va, v, base.gnn, seed_plan(base).gnn, {})
    rep[v] = {
        "scaler_provenance": sc.provenance,
        "scaler_equals_train_stats": bool(np.allclose(sc.mean, X.mean(0)) and np.allclose(sc.scale, np.where(X.std(0) == 0, 1, X.std(0)))),
        "scaler_differs_from_test_stats": bool(not np.allclose(sc.mean, np.vstack([variant_features(s["x"], v) for s in te]).mean(0))),
        "threshold_rederived_from_validation": bool(abs(re_th["p_thr"] - th["p_thr"]) < 1e-9),
        "p_thr": th["p_thr"], "p_thr_is_not_0.5": th["p_thr"] != 0.5,
        "retrain_identical_weights": all(torch.equal(a, b) for a, b in zip(models[v][0].state_dict().values(), m2.state_dict().values())),
        "retrain_identical_curve": curve2 == json.loads((G / v / "training_curve.json").read_text())["curve"],
        "coordination_columns_all_zero": bool(np.all(X[:, 8:12] == 0)) if v == "M7" else None,
    }
x = np.vstack([s["x"] for s in tr]); y = np.concatenate([s["y"] for s in tr])
rep["train_coordination_indicator_rates"] = {f"coord_{i+1}": {"honest": float(x[y == 0, 8 + i].mean()), "malicious": float(x[y == 1, 8 + i].mean())} for i in range(4)}
rep["train_graphs_with_edges"] = float(np.mean([s["edge_index"].shape[1] > 0 for s in tr]))
rep["test_m7_m8_identical_predictions_share"] = float(np.mean([np.array_equal(s["p"]["M7"], s["p"]["M8"]) for s in te]))
print(json.dumps(rep, indent=1))
(ROOT / "results/p4/verify_p4.json").write_text(json.dumps(rep, indent=1))

# Ablation inside M8: same weights, coordination columns zeroed at inference (isolates the features' contribution
# from the M7/M8 training-trajectory difference).
from fdia.gnn.train import node_metrics                                  # noqa: E402
m8, sc8, th8 = models["M8"]
yt = np.concatenate([s["y"] for s in te])
p_real = np.concatenate(predict(m8, te, "M8", sc8))
p_zero = np.concatenate(predict(m8, te, "M7", sc8))
rep["m8_coordination_ablation_test"] = {"with_coord": node_metrics(p_real, yt, th8["p_thr"]),
                                       "coord_zeroed": node_metrics(p_zero, yt, th8["p_thr"]),
                                       "nodes_with_changed_p": int((np.abs(p_real - p_zero) > 1e-9).sum()),
                                       "nodes": int(yt.size)}
print(json.dumps(rep["m8_coordination_ablation_test"], indent=1))
(ROOT / "results/p4/verify_p4.json").write_text(json.dumps(rep, indent=1))
