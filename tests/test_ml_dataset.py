import numpy as np
import pandas as pd
import pytest

from src.ml.config import (
    BINARY_COLS,
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    TARGET_LOG_COL,
    TARGET_RAW_COL,
    ID_COL,
    FEATURE_COLS,
)
from src.ml.dataset import load_gold_dataset, prepare_features, split_dataset


def _make_sample_gold_df(n: int = 30) -> pd.DataFrame:
    data = {ID_COL: [f"id_{i}" for i in range(n)]}
    prices = np.linspace(3_000_000, 30_000_000, n)
    data[TARGET_RAW_COL] = prices
    data[TARGET_LOG_COL] = np.log1p(prices)
    for col in BINARY_COLS:
        data[col] = np.zeros(n, dtype="float32")
    for col in NUMERIC_COLS:
        data[col] = np.full(n, 8.0, dtype="float32")
    for col in CATEGORICAL_COLS:
        data[col] = ["dell" if i % 2 == 0 else None for i in range(n)]
    return pd.DataFrame(data)


def test_load_and_prepare_gold_dataset(tmp_path):
    df = _make_sample_gold_df(25)
    parquet_dir = tmp_path / "gold_layer"
    parquet_dir.mkdir()
    df.to_parquet(parquet_dir / "part-0.parquet", index=False)

    loaded = load_gold_dataset(str(parquet_dir))
    assert len(loaded) == 25

    X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = split_dataset(
        loaded, test_size=0.2, random_state=42
    )
    assert len(X_train) == 20
    assert len(X_test) == 5
    for col in CATEGORICAL_COLS:
        assert not X_train[col].isna().any()
        assert (X_train[col] == "unknown").any()


def test_load_gold_dataset_raises_on_missing_columns(tmp_path):
    bad_df = pd.DataFrame({"post_id": ["1"], "target_price": [10_000_000.0]})
    parquet_dir = tmp_path / "bad_gold"
    parquet_dir.mkdir()
    bad_df.to_parquet(parquet_dir / "part-0.parquet", index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_gold_dataset(str(parquet_dir))


def test_split_dataset_no_row_overlap(tmp_path):
    df = _make_sample_gold_df(40)
    parquet_dir = tmp_path / "gold_layer"
    parquet_dir.mkdir()
    df.to_parquet(parquet_dir / "part-0.parquet", index=False)

    loaded = load_gold_dataset(str(parquet_dir))
    X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = split_dataset(
        loaded, test_size=0.25, random_state=42
    )
    train_idx = set(X_train.index)
    test_idx = set(X_test.index)
    assert train_idx.isdisjoint(test_idx)
    assert len(X_train) + len(X_test) == len(loaded)


def test_prepare_features_normalizes_categorical_and_numeric():
    df = _make_sample_gold_df(10)
    prepared = prepare_features(df)
    for col in CATEGORICAL_COLS:
        assert not prepared[col].isna().any()
        assert (prepared[col] == "unknown").any()
        assert prepared[col].dtype != np.float32
    for col in NUMERIC_COLS + BINARY_COLS:
        assert prepared[col].dtype == np.float32


def test_split_dataset_y_matches_log1p_y_raw(tmp_path):
    df = _make_sample_gold_df(20)
    parquet_dir = tmp_path / "gold_layer"
    parquet_dir.mkdir()
    df.to_parquet(parquet_dir / "part-0.parquet", index=False)

    loaded = load_gold_dataset(str(parquet_dir))
    _, _, y_train, _, y_raw_train, _ = split_dataset(loaded, random_state=42)
    expected = np.log1p(y_raw_train.values)
    np.testing.assert_allclose(y_train.values, expected)


def test_prepare_features_handles_categorical_dtype_with_nulls():
    df = _make_sample_gold_df(10)
    for col in CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col])
    prepared = prepare_features(df)
    for col in CATEGORICAL_COLS:
        assert not prepared[col].isna().any()
        assert (prepared[col] == "unknown").any()
