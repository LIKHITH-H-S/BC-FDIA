"""Server reference update — the approved majority-collusion mode (spec Area 5, option B; audit row 21).

Assumption added by this mode (reported with every result that uses it): the server holds a small trusted, correctly
labelled sample of `trust.server_records` validation records (half unaltered, half injected copies, fixed once from
the data seed) and trains one local update on it each round with the same local-training settings as the clients,
starting from W(r-1). Its update Δ_srv replaces the median update as the reference for deviation and similarity,
and replaces the non-member median in the coordination deviation gate. Test records are never used.
Main experiments use the median reference; this hook is installed only for `trust.reference: server` runs.
"""
from __future__ import annotations

import numpy as np

from ..attacks.client_data import ClientRoundData
from ..data.preprocess import scale
from ..seeding import rng


def server_records(prepared, cfg) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rec = prepared.eval_sets["val"].records
    bal = rec[rec.in_balanced_subset].sort_values("record_id")
    n = cfg.trust.server_records
    g = rng(cfg.split.data_seed, 31)
    pos = bal[bal.y == 1]; neg = bal[bal.y == 0]
    take = sorted(g.choice(len(neg), n // 2, replace=False).tolist())
    take_p = sorted(g.choice(len(pos), n - n // 2, replace=False).tolist())
    sel = np.concatenate([neg.iloc[take].index.values, pos.iloc[take_p].index.values])
    df = rec.loc[sel]
    X = scale(df[prepared.unique.feature_columns].to_numpy(float), prepared.ranges).astype(np.float32)
    return X, df.y.to_numpy().astype(np.int8), df.record_id.tolist()


class ServerReference:
    def __init__(self, X: np.ndarray, y: np.ndarray, record_ids: list[str], trainer, template, train_seed: int,
                 index: int):
        self.X, self.y, self.ids = X, y, record_ids
        self.trainer, self.template, self.train_seed, self.index = trainer, template, train_seed, index

    def on_round_state(self, st) -> None:
        data = ClientRoundData("server_reference", st.round, self.X, self.y, len(self.y))
        upd = self.trainer.train(st.global_before, self.template, data, self.train_seed, self.index)
        st.reference_delta = upd.delta.detach().cpu().numpy().astype(np.float64)

    def write(self, out_dir) -> dict:
        return {}
