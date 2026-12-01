from __future__ import annotations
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
    return df[list(FEATURE_COLS)]

def split_dataset(df, test_size=0.2, random_state=42):
    y_series = df[TARGET_LOG_COL]
    y_raw_series = df[TARGET_RAW_COL]
    X = prepare_features(df)
    strat = None
    try:
        strat = pd.qcut(y_series.rank(method="first"), q=min(4, max(2, len(y_series)//10)), duplicates="drop")
    except ValueError:
        strat = None
    return train_test_split(X, y_series, y_raw_series, test_size=test_size, random_state=random_state, stratify=strat)