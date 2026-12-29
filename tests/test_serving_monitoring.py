from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from fastapi.testclient import TestClient

from serving.app import app
from src.ml.artifacts import save_model_artifacts
from src.ml.config import BINARY_COLS, CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, TARGET_LOG_COL, TARGET_RAW_COL
from src.monitoring.reference import build_reference_profile


@pytest.fixture()
def monitored_env(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(40):
        row = {c: float(rng.integers(0, 2)) for c in BINARY_COLS}
        row.update({c: float(rng.uniform(4, 32)) for c in NUMERIC_COLS})
        row.update({c: rng.choice(["Apple", "Dell", "Lenovo"]) for c in CATEGORICAL_COLS})
        rows.append(row)
    X = pd.DataFrame(rows)[list(FEATURE_COLS)]
    raw_y = 10_000_000 + X["ram_gb_imputed"].to_numpy(dtype=float) * 500_000
    y_log = np.log1p(raw_y)
    raw_df = X.copy()
    raw_df[TARGET_RAW_COL] = raw_y
    raw_df[TARGET_LOG_COL] = y_log

    model = CatBoostRegressor(iterations=10, depth=3, verbose=False, allow_writing_files=False)
    model.fit(X, y_log, cat_features=list(CATEGORICAL_COLS))
    meta = {
        "schema": {
            "feature_cols": list(FEATURE_COLS),
            "categorical_cols": list(CATEGORICAL_COLS),
            "numeric_cols": list(NUMERIC_COLS),
            "binary_cols": list(BINARY_COLS),
            "numeric_defaults": {c: 0.0 for c in NUMERIC_COLS},
        },
        "params": {"depth": 3},
        "best_iteration": 10,
        "test_metrics": {"rel_error_p80": 0.15, "r2_log": 0.85, "mape_vnd": 0.12, "interval_coverage": 0.80},
    }
    ref = build_reference_profile(
        raw_gold_df=raw_df,
        X_train_prepared=X,
        y_train_log=y_log,
        y_pred_train_vnd=raw_y,
        fair_min_vnd=raw_y * 0.85,
        fair_max_vnd=raw_y * 1.15,
        test_metrics=meta["test_metrics"],
    )
    model_dir = tmp_path / "model"
    save_model_artifacts(model, str(model_dir), meta, list(FEATURE_COLS), reference_profile=ref)

    access_log = tmp_path / "logs" / "access.jsonl"
    inference_log = tmp_path / "logs" / "inference_events.jsonl"
    drift_log = tmp_path / "logs" / "drift_and_alerts.jsonl"

    monkeypatch.setenv("SERVING_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("SERVING_ACCESS_LOG_PATH", str(access_log))
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(inference_log))
    monkeypatch.setenv("DRIFT_ALERT_LOG_PATH", str(drift_log))
    monkeypatch.setenv("MONITORING_MIN_SAMPLES_FOR_DRIFT", "5")
    monkeypatch.setenv("MONITORING_BATCH_REPORT_PATH", str(tmp_path / "missing_batch.json"))
    return {"access_log": access_log, "inference_log": inference_log, "drift_log": drift_log}


def test_serving_metrics_headers_feedback_and_logs(monitored_env):
    valid_payload = {
        "brand": "Apple",
        "series": "MacBook Pro",
        "cpu_tier": "Apple M3 Pro",
        "gpu_chip": "Apple Silicon GPU",
        "ram_gb": 16,
        "ssd_gb": 512,
        "resolution": "3K",
        "has_warranty": True,
    }
    invalid_payload = {
        "brand": "Apple",
        "series": "ThinkPad",
        "cpu_tier": "Apple M3",
        "gpu_chip": "Apple Silicon GPU",
        "ram_gb": 16,
        "ssd_gb": 512,
        "resolution": "FHD",
    }

    with TestClient(app) as client:
        for _ in range(10):
            pred_resp = client.post("/api/v1/predictions", json=valid_payload)
            assert pred_resp.status_code == 200
            assert "X-Request-ID" in pred_resp.headers
            assert pred_resp.headers["X-Prediction-ID"].startswith("pred_")
            assert set(pred_resp.json().keys()) == {
                "predicted_price_vnd",
                "fair_price_min_vnd",
                "fair_price_max_vnd",
            }
            last_pred_id = pred_resp.headers["X-Prediction-ID"]
            last_price = pred_resp.json()["predicted_price_vnd"]

        bad_resp = client.post("/api/v1/predictions", json=invalid_payload)
        assert bad_resp.status_code == 422

        not_found = client.get("/api/v1/does-not-exist")
        assert not_found.status_code == 404

        fb_ok = client.post(
            "/api/v1/feedback",
            json={"prediction_id": last_pred_id, "actual_price_vnd": last_price, "notes": "sold"},
        )
        assert fb_ok.status_code == 200
        assert fb_ok.json()["within_fair_range"] is True
        assert fb_ok.json()["abs_error_vnd"] == 0

        fb_miss = client.post(
            "/api/v1/feedback",
            json={"prediction_id": "pred_nonexistent", "actual_price_vnd": 15_000_000},
        )
        assert fb_miss.status_code == 404

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        body = metrics_resp.text
        for metric_name in (
            "http_request_duration_seconds",
            "http_requests_total",
            "ml_inference_duration_seconds",
            "system_cpu_usage_ratio",
            "ml_raw_validation_errors_total",
            "ml_feature_drift_psi",
            "ml_predicted_price_vnd",
            "ml_accuracy_metric",
        ):
            assert metric_name in body, f"Missing Prometheus metric: {metric_name}"
        assert 'status_class="2xx"' in body
        assert 'status_class="4xx"' in body

        summary_resp = client.get("/api/v1/monitoring/summary")
        assert summary_resp.status_code == 200
        summary = summary_resp.json()
        assert summary["operational"]["model_loaded"] is True
        assert summary["operational"]["online_window_samples"] == 10
        assert summary["operational"]["validation_errors_422"] >= 1
        assert summary["accuracy"]["online_feedback_count"] == 1

    access_lines = [json.loads(l) for l in monitored_env["access_log"].read_text(encoding="utf-8").splitlines()]
    assert len(access_lines) >= 12
    assert all("request_id" in row and row["entry_point"] == "online_api" for row in access_lines)

    inf_lines = [json.loads(l) for l in monitored_env["inference_log"].read_text(encoding="utf-8").splitlines()]
    assert any(row["event"] == "ml_prediction" for row in inf_lines)
    assert any(row["event"] == "ml_feedback" for row in inf_lines)
