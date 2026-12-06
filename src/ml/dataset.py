from __future__ import annotations
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
from sklearn.model_selection import train_test_split
from src.ml.config import (
    BINARY_COLS, CATEGORICAL_COLS, NUMERIC_COLS,
    TARGET_LOG_COL, TARGET_RAW_COL, ID_COL, FEATURE_COLS
)

REQUIRED_COLS = [ID_COL, TARGET_RAW_COL, TARGET_LOG_COL, *FEATURE_COLS]

def load_gold_dataset(gold_dir: str) -> pd.DataFrame:
    try:
        df = pq.read_table(gold_dir, columns=REQUIRED_COLS).to_pandas()
    except Exception as e:
        raise ValueError(f"Missing required columns/cannot read Gold parquet at {gold_dir}: {e}") from e
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("Gold dataset is empty")
    return df

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype('string').fillna('unknown').astype(str)
    for c in NUMERIC_COLS + BINARY_COLS:
        df[c] = pd.to_numeric(df[c], errors='coerce').astype('float32')
    if "ssd_gb_imputed" in df.columns and "hdd_gb_imputed" in df.columns:
        no_storage = (df["ssd_gb_imputed"] == 0) & (df["hdd_gb_imputed"] == 0)
        df.loc[no_storage, "ssd_gb_imputed"] = np.nan
    return df[list(FEATURE_COLS)]

def impute_numeric_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame | None = None,
    numeric_cols: tuple[str, ...] = NUMERIC_COLS,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, float]]:
    """Compute medians strictly on X_train and fill missing numeric values without leakage."""
    X_tr = X_train.copy()
    X_te = X_test.copy() if X_test is not None else None
    medians = {
        c: 0.0 if pd.isna(v) else float(v)
        for c, v in X_tr[list(numeric_cols)].median().items()
    }
    for c, med in medians.items():
        X_tr[c] = X_tr[c].fillna(med).astype("float32")
        if X_te is not None and c in X_te.columns:
            X_te[c] = X_te[c].fillna(med).astype("float32")
    return X_tr, X_te, medians

def split_dataset(df, test_size=0.2, random_state=42, deduplicate: bool = False):
    if deduplicate:
        df = df.drop_duplicates(subset=list(FEATURE_COLS) + [TARGET_RAW_COL], keep="first").reset_index(drop=True)
    y_series = df[TARGET_LOG_COL]
    y_raw_series = df[TARGET_RAW_COL]
    X = prepare_features(df)
    strat = None
    try:
        strat = pd.qcut(y_series.rank(method="first"), q=min(4, max(2, len(y_series)//10)), duplicates="drop")
    except ValueError:
        strat = None
    return train_test_split(X, y_series, y_raw_series, test_size=test_size, random_state=random_state, stratify=strat)