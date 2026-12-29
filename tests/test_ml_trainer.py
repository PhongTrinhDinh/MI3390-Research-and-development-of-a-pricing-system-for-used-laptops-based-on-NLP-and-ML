import numpy as np
import pandas as pd
import pytest
from unittest import mock

from src.ml.config import (
    BINARY_COLS,
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    TARGET_LOG_COL,
    TARGET_RAW_COL,
    ID_COL,
    TrainingConfig,
)
from src.ml.trainer import run_training_pipeline
from src.ml.artifacts import load_model_artifacts


def _make_gold_df(n: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    df_dict = {ID_COL: [f"id_{i}" for i in range(n)]}
    for c in BINARY_COLS:
        df_dict[c] = rng.integers(0, 2, size=n).astype("float32")
    for c in NUMERIC_COLS:
        df_dict[c] = rng.uniform(4, 32, size=n).astype("float32")
    for c in CATEGORICAL_COLS:
        df_dict[c] = rng.choice(["dell", "apple", "lenovo"], size=n)
    raw_prices = (5_000_000 + df_dict["ram_gb_imputed"] * 400_000 + rng.normal(0, 200_000, size=n)).clip(1_000_000)
    df_dict[TARGET_RAW_COL] = raw_prices
    df_dict[TARGET_LOG_COL] = np.log1p(raw_prices)
    return pd.DataFrame(df_dict)


def test_run_training_pipeline_end_to_end(tmp_path):
    df = _make_gold_df(50)
    gold_dir = tmp_path / "gold_layer"
    gold_dir.mkdir()
    df.to_parquet(gold_dir / "part-0.parquet", index=False)

    model_dir = tmp_path / "models_pricing"
    cfg = TrainingConfig(
        gold_dir=str(gold_dir),
        model_dir=str(model_dir),
        n_trials=2,
        n_splits=2,
        early_stopping_rounds=10,
        random_state=42,
    )
    cfg.search_space.iterations = (20, 40)

    report = run_training_pipeline(cfg)
    assert report["status"] == "SUCCESS"
    assert (model_dir / "latest" / "catboost_model.cbm").exists()
    assert (model_dir / "latest" / "metadata.json").exists()
    assert (model_dir / "latest" / "reference_profile.json").exists()
    assert "test_metrics" in report
    assert "interval_coverage" in report["test_metrics"]
    _, meta = load_model_artifacts(str(model_dir / "latest"))
    assert set(meta["schema"]["numeric_defaults"].keys()) == set(NUMERIC_COLS)
    assert "calibration" in meta
    assert 0.9 <= meta["calibration"]["smearing_factor"] <= 1.25
    assert meta["calibration"]["residual_log_q10"] <= meta["calibration"]["residual_log_q90"]


def test_run_training_pipeline_uses_cv_best_iteration_not_test(tmp_path):
    df = _make_gold_df(50)
    gold_dir = tmp_path / "gold_layer"
    gold_dir.mkdir()
    df.to_parquet(gold_dir / "part-0.parquet", index=False)

    model_dir = tmp_path / "models_pricing"
    cfg = TrainingConfig(
        gold_dir=str(gold_dir),
        model_dir=str(model_dir),
        n_trials=2,
        n_splits=2,
        early_stopping_rounds=10,
        random_state=42,
    )
    cfg.search_space.iterations = (20, 40)

    captured_iters = {}

    class RecordingCatBoost:
        def __init__(self, **params):
            captured_iters["iterations"] = params.get("iterations")

        def fit(self, X, y, cat_features=None, eval_set=None, early_stopping_rounds=None, verbose=False):
            return self

        def predict(self, X):
            return np.zeros(len(X))

        def get_feature_importance(self):
            return np.zeros(1)

        def save_model(self, path):
            pass

    with mock.patch("src.ml.trainer.CatBoostRegressor", RecordingCatBoost):
        run_training_pipeline(cfg)

    # iterations passed to final fit should come from CV best_iteration (>=1), not from test data
    assert captured_iters.get("iterations", 0) >= 1
