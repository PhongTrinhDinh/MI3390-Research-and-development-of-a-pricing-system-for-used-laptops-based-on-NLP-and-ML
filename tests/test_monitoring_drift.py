from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.config import BINARY_COLS, CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, TARGET_LOG_COL, TARGET_RAW_COL
from src.ml.metrics import evaluate_prediction
from src.monitoring.config import MonitoringConfig
from src.monitoring.drift_detector import (
    compute_categorical_drift,
    compute_ks_from_quantiles,
    compute_numeric_psi,
    evaluate_accuracy_metrics,
    evaluate_drift_dataframe,
)
from src.monitoring.reference import build_reference_profile


def _make_sample_df(n: int = 400, seed: int = 42, ram_shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {}
    for c in BINARY_COLS:
        data[c] = rng.integers(0, 2, size=n).astype("float32")
    for c in NUMERIC_COLS:
        base = rng.normal(loc=16.0 + ram_shift, scale=4.0, size=n).clip(4.0, 128.0) if c == "ram_gb_imputed" else rng.uniform(10, 512, size=n)
        data[c] = base.astype("float32")
    for c in CATEGORICAL_COLS:
        data[c] = rng.choice(["Apple", "Dell", "Lenovo", "ASUS"], size=n)
    raw_price = (8_000_000 + np.asarray(data["ram_gb_imputed"], dtype=float) * 400_000).clip(1_000_000)
    data[TARGET_RAW_COL] = raw_price
    data[TARGET_LOG_COL] = np.log1p(raw_price)
    return pd.DataFrame(data)


def test_numeric_psi_and_ks_same_vs_shifted_distribution():
    ref_df = _make_sample_df(n=500, seed=1)
    same_df = _make_sample_df(n=500, seed=2)
    shifted_df = _make_sample_df(n=500, seed=3, ram_shift=48.0)

    pred_vnd = ref_df[TARGET_RAW_COL].to_numpy(dtype=float)
    profile = build_reference_profile(
        raw_gold_df=ref_df,
        X_train_prepared=ref_df[list(FEATURE_COLS)],
        y_train_log=ref_df[TARGET_LOG_COL],
        y_pred_train_vnd=pred_vnd,
        fair_min_vnd=pred_vnd * 0.85,
        fair_max_vnd=pred_vnd * 1.15,
        test_metrics={"r2_log": 0.88, "mape_vnd": 0.14},
    )

    ram_spec = profile["features"]["numeric"]["ram_gb_imputed"]
    psi_same = compute_numeric_psi(ram_spec["bin_edges"], ram_spec["bin_probs"], same_df["ram_gb_imputed"])
    ks_same = compute_ks_from_quantiles(ram_spec["quantile_grid"], ram_spec["quantile_values"], same_df["ram_gb_imputed"])
    assert psi_same < 0.08
    assert ks_same < 0.12

    psi_shift = compute_numeric_psi(ram_spec["bin_edges"], ram_spec["bin_probs"], shifted_df["ram_gb_imputed"])
    ks_shift = compute_ks_from_quantiles(ram_spec["quantile_grid"], ram_spec["quantile_values"], shifted_df["ram_gb_imputed"])
    assert psi_shift > 0.25
    assert ks_shift > 0.50

    report = evaluate_drift_dataframe(
        df=shifted_df[list(FEATURE_COLS)],
        reference_profile=profile,
        pred_vnd=shifted_df[TARGET_RAW_COL].to_numpy(dtype=float),
        config=MonitoringConfig(),
        source="batch",
    )
    assert report.status == "critical"
    assert "ram_gb_imputed" in report.critical_feature_drifts


def test_categorical_drift_detects_unseen_labels():
    ref_probs = {"Apple": 0.25, "Dell": 0.25, "Lenovo": 0.25, "ASUS": 0.25}
    same_res = compute_categorical_drift(ref_probs, ["Apple", "Dell", "Lenovo", "ASUS"] * 50)
    assert same_res["psi"] == pytest.approx(0.0, abs=1e-4)
    assert same_res["js_divergence"] == pytest.approx(0.0, abs=1e-4)
    assert same_res["unseen_rate"] == 0.0

    unseen_res = compute_categorical_drift(ref_probs, ["BrandNewCo"] * 80 + ["unknown"] * 20)
    assert unseen_res["psi"] > 0.25
    assert unseen_res["js_divergence"] > 0.5
    assert unseen_res["unseen_rate"] == 1.0
    assert unseen_res["unknown_rate"] == 0.2


def test_evaluate_accuracy_metrics_matches_ml_metrics_and_coverage():
    rng = np.random.default_rng(11)
    y_true_vnd = rng.uniform(5_000_000, 30_000_000, size=100)
    noise = rng.normal(0.0, 0.12, size=100)
    y_pred_log = np.log1p(y_true_vnd) + noise
    y_pred_vnd = np.expm1(y_pred_log)

    sklearn_metrics = evaluate_prediction(np.log1p(y_true_vnd), y_pred_log, y_true_vnd, smearing_factor=1.0)
    fair_min = y_pred_vnd * 0.85
    fair_max = y_pred_vnd * 1.15
    np_metrics = evaluate_accuracy_metrics(
        actual_vnd=y_true_vnd,
        predicted_vnd=y_pred_vnd,
        fair_min_vnd=fair_min,
        fair_max_vnd=fair_max,
        reference_metrics={"r2_log": 0.90, "mape_vnd": 0.10},
    )

    for key in ("r2_log", "rmse_log", "mae_log", "rmse_vnd", "mae_vnd", "median_ae_vnd", "mape_vnd", "rel_error_p80"):
        assert np_metrics[key] == pytest.approx(sklearn_metrics[key], rel=1e-4, abs=1e-4)
    expected_cov = float(np.mean((y_true_vnd >= fair_min) & (y_true_vnd <= fair_max)))
    assert np_metrics["interval_coverage"] == pytest.approx(expected_cov, abs=1e-5)
    assert "r2_log_delta" in np_metrics["deltas"]
