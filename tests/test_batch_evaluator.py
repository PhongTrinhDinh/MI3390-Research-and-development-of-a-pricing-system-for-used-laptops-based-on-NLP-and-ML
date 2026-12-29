from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.ml.artifacts import save_model_artifacts
from src.ml.config import BINARY_COLS, CATEGORICAL_COLS, FEATURE_COLS, ID_COL, NUMERIC_COLS, TARGET_LOG_COL, TARGET_RAW_COL
from src.monitoring.batch_evaluator import run_batch_evaluation
from src.monitoring.config import MonitoringConfig
from src.monitoring.reference import build_reference_profile


def _make_gold(n: int, seed: int, ram_loc: float, price_mult: float = 1.0, brand: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {ID_COL: [f"post_{i}" for i in range(n)]}
    for c in BINARY_COLS:
        data[c] = rng.integers(0, 2, size=n).astype("float32")
    for c in NUMERIC_COLS:
        if c == "ram_gb_imputed":
            data[c] = rng.normal(loc=ram_loc, scale=2.0, size=n).clip(4.0, 128.0).astype("float32")
        else:
            data[c] = rng.uniform(10, 512, size=n).astype("float32")
    for c in CATEGORICAL_COLS:
        if brand is not None and c == "canonical_brand":
            data[c] = [brand] * n
        else:
            data[c] = rng.choice(["Apple", "Dell", "Lenovo"], size=n)
    raw_price = (8_000_000 + np.asarray(data["ram_gb_imputed"], dtype=float) * 400_000) * price_mult
    data[TARGET_RAW_COL] = raw_price
    data[TARGET_LOG_COL] = np.log1p(raw_price)
    return pd.DataFrame(data)


def test_batch_evaluator_detects_drift_and_emits_report_and_alerts(tmp_path):
    train_df = _make_gold(n=80, seed=1, ram_loc=16.0)
    drifted_df = _make_gold(n=60, seed=2, ram_loc=64.0, price_mult=1.5, brand="unknown")

    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    drifted_df.to_parquet(gold_dir / "part-0.parquet", index=False)

    silver_dir = tmp_path / "silver"
    silver_dir.mkdir()
    pd.concat([drifted_df, drifted_df.head(20)], ignore_index=True).to_parquet(silver_dir / "part-0.parquet", index=False)

    model = CatBoostRegressor(iterations=15, depth=3, verbose=False, allow_writing_files=False)
    model.fit(train_df[list(FEATURE_COLS)], train_df[TARGET_LOG_COL], cat_features=list(CATEGORICAL_COLS))
    y_pred = train_df[TARGET_RAW_COL].to_numpy(dtype=float)
    meta = {
        "schema": {
            "feature_cols": list(FEATURE_COLS),
            "categorical_cols": list(CATEGORICAL_COLS),
            "numeric_cols": list(NUMERIC_COLS),
            "binary_cols": list(BINARY_COLS),
            "numeric_defaults": {c: 0.0 for c in NUMERIC_COLS},
        },
        "params": {"depth": 3},
        "best_iteration": 15,
        "test_metrics": {"r2_log": 0.90, "mape_vnd": 0.08, "interval_coverage": 0.85},
    }
    ref = build_reference_profile(
        raw_gold_df=train_df,
        X_train_prepared=train_df[list(FEATURE_COLS)],
        y_train_log=train_df[TARGET_LOG_COL],
        y_pred_train_vnd=y_pred,
        fair_min_vnd=y_pred * 0.85,
        fair_max_vnd=y_pred * 1.15,
        test_metrics=meta["test_metrics"],
    )
    model_dir = tmp_path / "model"
    save_model_artifacts(model, str(model_dir), meta, list(FEATURE_COLS), reference_profile=ref)

    report_path = tmp_path / "monitoring" / "latest_batch_report.json"
    drift_log_path = tmp_path / "logs" / "drift_and_alerts.jsonl"
    cfg = MonitoringConfig(
        batch_report_path=str(report_path),
        drift_alert_log_path=str(drift_log_path),
    )

    report = run_batch_evaluation(
        gold_dir=str(gold_dir),
        model_dir=str(model_dir),
        silver_dir=str(silver_dir),
        output_path=str(report_path),
        config=cfg,
    )

    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["drift"]["status"] == "critical"
    assert "ram_gb_imputed" in saved["drift"]["critical_feature_drifts"]
    assert saved["raw_input_health"]["outlier_filtered_rate"] == 0.25
    assert saved["raw_input_health"]["max_categorical_unknown_rate"] == 1.0
    alert_names = {a["alert_name"] for a in report["alerts_triggered"]}
    assert "CriticalFeatureDataDrift" in alert_names
    assert "RawInputValidationOrUnknownSpike" in alert_names
    assert drift_log_path.is_file()
