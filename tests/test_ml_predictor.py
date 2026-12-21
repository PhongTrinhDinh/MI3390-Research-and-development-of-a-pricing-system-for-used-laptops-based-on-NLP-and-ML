import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.ml.config import BINARY_COLS, NUMERIC_COLS, CATEGORICAL_COLS
from src.ml.artifacts import save_model_artifacts
from src.ml.predictor import LaptopPricePredictor


def _make_training_df(n: int = 20):
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        row = {c: float(rng.integers(0, 2)) for c in BINARY_COLS}
        row.update({c: float(rng.uniform(4, 32)) for c in NUMERIC_COLS})
        row.update({c: rng.choice(["dell", "apple", "lenovo"]) for c in CATEGORICAL_COLS})
        rows.append(row)
    X = pd.DataFrame(rows)
    y = np.log1p(5_000_000 + X["ram_gb_imputed"] * 400_000 + rng.normal(0, 200_000, size=n))
    return X, y


def test_predictor_handles_missing_and_unseen_categories(tmp_path):
    X, y = _make_training_df(20)
    cols = list(X.columns)
    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    meta = {
        "feature_cols": cols,
        "categorical_cols": list(CATEGORICAL_COLS),
        "numeric_cols": list(NUMERIC_COLS),
        "binary_cols": list(BINARY_COLS),
        "test_metrics": {"rel_error_p80": 0.15},
    }
    save_model_artifacts(model, str(tmp_path), meta, cols)

    predictor = LaptopPricePredictor(str(tmp_path))
    result = predictor.predict_one({"canonical_brand": "unseen_brand", "ram_gb_imputed": 16.0})
    assert result["predicted_price_vnd"] > 0
    assert result["fair_price_min_vnd"] <= result["predicted_price_vnd"] <= result["fair_price_max_vnd"]


def test_predictor_fills_missing_numeric_with_zero(tmp_path):
    X, y = _make_training_df(20)
    cols = list(X.columns)
    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    meta = {
        "feature_cols": cols,
        "categorical_cols": list(CATEGORICAL_COLS),
        "numeric_cols": list(NUMERIC_COLS),
        "binary_cols": list(BINARY_COLS),
        "test_metrics": {"rel_error_p80": 0.15},
    }
    save_model_artifacts(model, str(tmp_path), meta, cols)

    predictor = LaptopPricePredictor(str(tmp_path))
    result = predictor.predict_one({"ram_gb_imputed": 16.0})
    assert result["predicted_price_vnd"] > 0


def test_predictor_batch_returns_dataframe_with_bands(tmp_path):
    X, y = _make_training_df(10)
    cols = list(X.columns)
    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    meta = {
        "feature_cols": cols,
        "categorical_cols": list(CATEGORICAL_COLS),
        "numeric_cols": list(NUMERIC_COLS),
        "binary_cols": list(BINARY_COLS),
        "test_metrics": {"rel_error_p80": 0.15},
    }
    save_model_artifacts(model, str(tmp_path), meta, cols)

    predictor = LaptopPricePredictor(str(tmp_path))
    out = predictor.predict_batch(X)
    assert len(out) == 10
    for col in ("predicted_log_price", "predicted_price_vnd", "fair_price_min_vnd", "fair_price_max_vnd"):
        assert col in out.columns
    assert (out["fair_price_min_vnd"] <= out["predicted_price_vnd"]).all()
    assert (out["predicted_price_vnd"] <= out["fair_price_max_vnd"]).all()


def test_predictor_uses_schema_numeric_defaults_and_handles_nan_categorical(tmp_path):
    X, y = _make_training_df(20)
    cols = list(X.columns)
    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    numeric_defaults = {c: 16.0 for c in NUMERIC_COLS}
    meta = {
        "schema": {
            "feature_cols": cols,
            "categorical_cols": list(CATEGORICAL_COLS),
            "numeric_cols": list(NUMERIC_COLS),
            "binary_cols": list(BINARY_COLS),
            "numeric_defaults": numeric_defaults,
        },
        "test_metrics": {"rel_error_p80": 0.15},
    }
    save_model_artifacts(model, str(tmp_path), meta, cols)

    predictor = LaptopPricePredictor(str(tmp_path))
    aligned = predictor._align(pd.DataFrame([{"canonical_brand": float("nan"), "ram_gb_imputed": 32.0}]))
    assert aligned["canonical_brand"].iloc[0] == "unknown"
    assert aligned["ram_gb_imputed"].iloc[0] == 32.0
    assert aligned["screen_size_inch_imputed"].iloc[0] == 16.0
    assert aligned["has_warranty"].iloc[0] == 0.0


def test_predictor_uses_asymmetric_calibration_bounds_when_present(tmp_path):
    X, y = _make_training_df(20)
    cols = list(X.columns)
    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    meta = {
        "schema": {
            "feature_cols": cols,
            "categorical_cols": list(CATEGORICAL_COLS),
            "numeric_cols": list(NUMERIC_COLS),
            "binary_cols": list(BINARY_COLS),
            "numeric_defaults": {c: 0.0 for c in NUMERIC_COLS},
        },
        "calibration": {
            "smearing_factor": 1.05,
            "residual_log_q10": -0.25,
            "residual_log_q90": 0.30,
        },
        "test_metrics": {"rel_error_p80": 0.50},
    }
    save_model_artifacts(model, str(tmp_path), meta, cols)

    predictor = LaptopPricePredictor(str(tmp_path))
    result = predictor.predict_one({"ram_gb_imputed": 16.0})
    assert result["fair_price_min_vnd"] < result["predicted_price_vnd"] < result["fair_price_max_vnd"]
    # Asymmetric log quantiles: upper spread > lower spread
    upper = result["fair_price_max_vnd"] - result["predicted_price_vnd"]
    lower = result["predicted_price_vnd"] - result["fair_price_min_vnd"]
    assert upper > lower


def test_run_batch_prediction_writes_parquet(tmp_path):
    from src.ml.config import ID_COL, TARGET_LOG_COL, TARGET_RAW_COL
    from src.ml.predictor import run_batch_prediction

    X, y = _make_training_df(12)
    cols = list(X.columns)
    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    model_dir = tmp_path / "model"
    save_model_artifacts(model, str(model_dir), {"test_metrics": {"rel_error_p80": 0.15}}, cols)

    gold_df = X.copy()
    gold_df[ID_COL] = [f"id_{i}" for i in range(len(X))]
    gold_df[TARGET_LOG_COL] = y
    gold_df[TARGET_RAW_COL] = np.expm1(y)
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    gold_df.to_parquet(gold_dir / "part-0.parquet", index=False)

    out_path = tmp_path / "preds" / "predictions_latest.parquet"
    count = run_batch_prediction(str(gold_dir), str(model_dir), str(out_path))
    assert count == 12
    assert out_path.exists()
    written = pd.read_parquet(out_path)
    assert "predicted_price_vnd" in written.columns
    assert len(written) == 12


def test_predictor_masks_zero_storage_to_default_median(tmp_path):
    X, y = _make_training_df(20)
    cols = list(X.columns)
    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y, cat_features=list(CATEGORICAL_COLS))
    numeric_defaults = {c: 0.0 for c in NUMERIC_COLS}
    numeric_defaults["ssd_gb_imputed"] = 256.0
    meta = {
        "schema": {
            "feature_cols": cols,
            "categorical_cols": list(CATEGORICAL_COLS),
            "numeric_cols": list(NUMERIC_COLS),
            "binary_cols": list(BINARY_COLS),
            "numeric_defaults": numeric_defaults,
        },
        "test_metrics": {"rel_error_p80": 0.15},
    }
    save_model_artifacts(model, str(tmp_path), meta, cols)

    predictor = LaptopPricePredictor(str(tmp_path))
    aligned = predictor._align(
        pd.DataFrame([
            {"ssd_gb_imputed": 0.0, "hdd_gb_imputed": 0.0},
            {"ssd_gb_imputed": 0.0, "hdd_gb_imputed": 1000.0},
        ])
    )
    assert aligned["ssd_gb_imputed"].iloc[0] == 256.0
    assert aligned["ssd_gb_imputed"].iloc[1] == 0.0
