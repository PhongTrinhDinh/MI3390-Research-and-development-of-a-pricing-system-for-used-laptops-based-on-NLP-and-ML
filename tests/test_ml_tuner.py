import numpy as np
import pandas as pd
import pytest
from unittest import mock

from src.ml.config import (
    BINARY_COLS,
    NUMERIC_COLS,
    CATEGORICAL_COLS,
    TrainingConfig,
)
from src.ml.tuner import tune_catboost_bayesian, TuningResult


def _make_synthetic_features(n: int = 40):
    rng = np.random.default_rng(42)
    data = {}
    for c in BINARY_COLS:
        data[c] = rng.integers(0, 2, size=n).astype("float32")
    for c in NUMERIC_COLS:
        data[c] = rng.uniform(4, 32, size=n).astype("float32")
    for c in CATEGORICAL_COLS:
        data[c] = rng.choice(["dell", "asus", "apple"], size=n).tolist()
    X = pd.DataFrame(data)
    y = pd.Series(15.0 + 0.05 * X["ram_gb_imputed"] + rng.normal(0, 0.05, size=n))
    return X, y


def test_tune_catboost_bayesian_returns_valid_params():
    X, y = _make_synthetic_features(40)
    cfg = TrainingConfig(n_trials=2, n_splits=2, early_stopping_rounds=10, random_state=42)
    cfg.search_space.iterations = (20, 40)

    res = tune_catboost_bayesian(X, y, cfg)
    assert isinstance(res, TuningResult)
    assert res.n_trials == 2
    assert res.best_cv_rmse_log > 0
    assert res.best_iteration >= 1
    for key in ("learning_rate", "depth", "l2_leaf_reg"):
        assert key in res.best_params


def test_tune_catboost_bayesian_rejects_too_few_rows():
    X, y = _make_synthetic_features(3)
    cfg = TrainingConfig(n_trials=1, n_splits=5)
    with pytest.raises(ValueError, match="n_splits"):
        tune_catboost_bayesian(X, y, cfg)


def test_tuner_uses_cat_features_natively():
    X, y = _make_synthetic_features(20)
    cfg = TrainingConfig(n_trials=1, n_splits=2, early_stopping_rounds=5, random_state=42)
    cfg.search_space.iterations = (10, 20)

    captured = {}

    class RecordingCatBoost:
        def __init__(self, **params):
            self.params = params
            self.best_iteration_ = 5

        def fit(self, X, y, cat_features=None, eval_set=None, early_stopping_rounds=None, verbose=False):
            captured["cat_features"] = cat_features
            return self

        def predict(self, X):
            return np.zeros(len(X))

    with mock.patch("src.ml.tuner.CatBoostRegressor", RecordingCatBoost):
        res = tune_catboost_bayesian(X, y, cfg)
    assert captured["cat_features"] == list(CATEGORICAL_COLS)


def test_tuner_allow_writing_files_false():
    X, y = _make_synthetic_features(20)
    cfg = TrainingConfig(n_trials=1, n_splits=2, early_stopping_rounds=5, random_state=42)
    cfg.search_space.iterations = (10, 20)

    captured_kwargs = {}

    class RecordingCatBoost:
        def __init__(self, **params):
            captured_kwargs.update(params)
            self.best_iteration_ = 5

        def fit(self, X, y, cat_features=None, eval_set=None, early_stopping_rounds=None, verbose=False):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    with mock.patch("src.ml.tuner.CatBoostRegressor", RecordingCatBoost):
        tune_catboost_bayesian(X, y, cfg)
    assert captured_kwargs.get("allow_writing_files") is False
    assert captured_kwargs.get("use_best_model") is True


def test_tuner_converts_zero_based_best_iteration_to_positive_tree_count():
    X, y = _make_synthetic_features(20)
    cfg = TrainingConfig(n_trials=1, n_splits=2, early_stopping_rounds=5, random_state=42)
    cfg.search_space.iterations = (10, 20)

    class ZeroIterCatBoost:
        def __init__(self, **params):
            self.best_iteration_ = 0

        def fit(self, X, y, cat_features=None, eval_set=None, early_stopping_rounds=None, verbose=False):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    with mock.patch("src.ml.tuner.CatBoostRegressor", ZeroIterCatBoost):
        res = tune_catboost_bayesian(X, y, cfg)
    assert res.best_iteration == 1
