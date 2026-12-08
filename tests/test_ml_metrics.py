import numpy as np
import pytest

from src.ml.metrics import evaluate_prediction, log_to_vnd


def test_log_to_vnd_clamps_negative_and_returns_positive():
    out = log_to_vnd(np.array([-5.0, np.log1p(10_000_000.0)]))
    assert out[0] == 0.0
    assert np.isclose(out[1], 10_000_000.0, rtol=1e-6)


def test_log_to_vnd_guards_overflow():
    out = log_to_vnd(np.array([100.0]))
    assert np.isfinite(out[0])
    assert out[0] >= 0.0


def test_evaluate_prediction_returns_log_and_vnd_metrics():
    y_raw = np.array([5_000_000.0, 10_000_000.0, 20_000_000.0, 30_000_000.0])
    y_log = np.log1p(y_raw)
    y_pred_log = y_log + np.array([0.05, -0.05, 0.02, -0.02])

    metrics = evaluate_prediction(y_log, y_pred_log, y_raw)
    expected_keys = {
        "r2_log",
        "rmse_log",
        "mae_log",
        "rmse_vnd",
        "mae_vnd",
        "median_ae_vnd",
        "mape_vnd",
        "rel_error_p80",
    }
    assert expected_keys.issubset(metrics.keys())
    assert metrics["rmse_log"] > 0
    assert metrics["mae_vnd"] > 0


def test_evaluate_prediction_without_y_raw_returns_log_only():
    y_log = np.log1p(np.array([5_000_000.0, 10_000_000.0, 20_000_000.0]))
    y_pred_log = y_log + 0.01

    metrics = evaluate_prediction(y_log, y_pred_log)
    assert "r2_log" in metrics
    assert "rmse_log" in metrics
    assert "mae_log" in metrics
    assert "rmse_vnd" not in metrics
    assert "mae_vnd" not in metrics


def test_evaluate_prediction_uses_y_raw_directly_and_smearing():
    y_raw = np.array([10_000_000.0, 20_000_000.0])
    y_log = np.log1p(y_raw)
    m_plain = evaluate_prediction(y_log, y_log, y_raw=y_raw, smearing_factor=1.0)
    m_smear = evaluate_prediction(y_log, y_log, y_raw=y_raw, smearing_factor=1.1)
    assert m_plain["mae_vnd"] == 0.0
    assert m_smear["mae_vnd"] > 0.0


def test_log_to_vnd_does_not_require_sklearn(monkeypatch):
    import importlib
    import sys
    import src.ml.metrics as metrics_mod

    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.metrics", None)
    reloaded = importlib.reload(metrics_mod)
    out = reloaded.log_to_vnd(np.array([np.log1p(12_000_000.0)]))
    assert np.isclose(out[0], 12_000_000.0, rtol=1e-6)
    importlib.reload(metrics_mod)
