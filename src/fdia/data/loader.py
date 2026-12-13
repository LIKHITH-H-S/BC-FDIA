"""Load ExpandedDataSet_1.xlsx and remove exact duplicate rows."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import DatasetCfg

log = logging.getLogger(__name__)


@dataclass
class UniqueDataset:
    """1,000 unique rows. `base_row_index` (0..n-1) identifies a row everywhere downstream;
    `source_row` is its 0-based row position in the original sheet."""
    frame: pd.DataFrame
    feature_columns: list[str]
    metadata_columns: list[str]
    stats: dict

    @property
    def features(self) -> pd.DataFrame:
        return self.frame[self.feature_columns]


def load_raw(cfg: DatasetCfg, root: Path) -> pd.DataFrame:
    df = pd.read_excel(root / cfg.path, sheet_name=cfg.sheet)
    if df.shape != (cfg.expected_rows, cfg.expected_columns):
        raise ValueError(f"expected {cfg.expected_rows}x{cfg.expected_columns}, got {df.shape}")
    missing = [c for c in cfg.feature_columns + cfg.metadata_columns + cfg.drop_columns if c not in df.columns]
    if missing:
        raise ValueError(f"columns missing from dataset: {missing}")
    return df


def deduplicate(df: pd.DataFrame, cfg: DatasetCfg) -> UniqueDataset:
    """Drop exact duplicate rows (all original columns compared), keeping the first occurrence."""
    original = len(df)
    dup_mask = df.duplicated(keep="first")
    unique = df.loc[~dup_mask].copy()
    if len(unique) != cfg.expected_unique_rows:
        raise ValueError(f"expected {cfg.expected_unique_rows} unique rows, got {len(unique)}")
    unique.insert(0, "source_row", unique.index.astype(int))
    unique = unique.drop(columns=cfg.drop_columns).reset_index(drop=True)
    unique.insert(0, "base_row_index", range(len(unique)))
    nulls = unique[cfg.feature_columns].isna().sum()
    if nulls.any():
        raise ValueError(f"feature columns contain missing values: {nulls[nulls > 0].to_dict()}")
    stats = {
        "original_rows": original,
        "original_columns": int(df.shape[1]),
        "duplicate_rows_removed": int(dup_mask.sum()),
        "unique_rows": len(unique),
        "feature_columns": list(cfg.feature_columns),
        "metadata_columns": list(cfg.metadata_columns),
        "dropped_columns": list(cfg.drop_columns),
    }
    log.info("dataset: %d rows -> %d duplicates removed -> %d unique rows",
             original, stats["duplicate_rows_removed"], len(unique))
    log.info("features (%d): %s", len(cfg.feature_columns), cfg.feature_columns)
    log.info("metadata (not labels): %s", cfg.metadata_columns)
    return UniqueDataset(unique, list(cfg.feature_columns), list(cfg.metadata_columns), stats)


def load_unique(cfg: DatasetCfg, root: Path) -> UniqueDataset:
    return deduplicate(load_raw(cfg, root), cfg)
