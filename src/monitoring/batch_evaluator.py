from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.ml.artifacts import load_reference_profile
from src.ml.config import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_RAW_COL
from src.ml.dataset import load_gold_dataset, prepare_features
from src.ml.predictor import LaptopPricePredictor
from src.monitoring.alerter import WebhookAlerter
from src.monitoring.config import MonitoringConfig
from src.monitoring.drift_detector import (
    DriftReport,
    evaluate_accuracy_metrics,
    evaluate_drift_dataframe,
)
from src.monitoring.structured_logger import JsonlEventLogger, bind_log_context


def _count_parquet_rows(path: str | Path | None) -> int | None:
    if not path:
        return None
    target = Path(path)
    if not target.exists():
        return None
    try:
        return int(pq.read_table(str(target)).num_rows)
    except Exception:
        return None


def _compute_raw_input_health(
    raw_gold_df: pd.DataFrame,
    silver_row_count: int | None = None,
) -> dict[str, Any]:
    gold_count = len(raw_gold_df)
    missing_rates: dict[str, float] = {}
    for col in NUMERIC_COLS:
        if col in raw_gold_df.columns and gold_count > 0:
            missing_rates[col] = round(float(pd.to_numeric(raw_gold_df[col], errors="coerce").isna().mean()), 6)
        else:
            missing_rates[col] = 0.0

    unknown_rates: dict[str, float] = {}
    worst_col = "unknown"
    max_unknown = 0.0
    for col in CATEGORICAL_COLS:
        if col in raw_gold_df.columns and gold_count > 0:
            vals = raw_gold_df[col].astype("string").fillna("unknown").astype(str).str.lower()
            rate = float((vals == "unknown").mean())
            unknown_rates[col] = round(rate, 6)
            if rate > max_unknown:
                max_unknown = rate
                worst_col = col
        else:
            unknown_rates[col] = 0.0

    outlier_filtered_rate: float | None = None
    if silver_row_count and silver_row_count > 0:
        outlier_filtered_rate = round(max(0.0, 1.0 - (gold_count / float(silver_row_count))), 6)

    return {
        "gold_row_count": int(gold_count),
        "silver_row_count": silver_row_count,
        "outlier_filtered_rate": outlier_filtered_rate,
        "numeric_missing_rates": missing_rates,
        "categorical_unknown_rates": unknown_rates,
        "max_categorical_unknown_rate": round(max_unknown, 6),
        "worst_unknown_column": worst_col,
    }


def run_batch_evaluation(
    gold_dir: str,
    model_dir: str,
    silver_dir: str | None = None,
    output_path: str | None = None,
    config: MonitoringConfig | None = None,
    alerter: WebhookAlerter | None = None,
    drift_logger: JsonlEventLogger | None = None,
) -> dict[str, Any]:
    """Evaluate raw input health, feature/prediction drift, and ground-truth accuracy on a Gold batch."""
    cfg = config or MonitoringConfig.from_env()
    out_file = Path(output_path or cfg.batch_report_path)
    event_logger = drift_logger or JsonlEventLogger("drift_and_alerts", cfg.drift_alert_log_path)
    dispatcher = alerter or WebhookAlerter(
        webhook_url=cfg.alert_webhook_url,
        cooldown_seconds=cfg.alert_cooldown_seconds,
        drift_logger=event_logger,
    )

    run_id = f"batch_{uuid.uuid4().hex[:12]}"
    with bind_log_context(request_id=run_id, entry_point="weekly_batch"):
        gold_df = load_gold_dataset(gold_dir)
        silver_count = _count_parquet_rows(silver_dir)
        raw_health = _compute_raw_input_health(gold_df, silver_row_count=silver_count)

        predictor = LaptopPricePredictor(model_dir)
        preds_df = predictor.predict_batch(gold_df)
        reference_profile = load_reference_profile(model_dir)
        baseline_metrics = dict(
            (reference_profile or {}).get("baseline_metrics")
            or (predictor.metadata.get("test_metrics") or {})
        )

        # Prepare imputed features identically to predictor for fair covariate drift comparison
        prepared = prepare_features(gold_df)
        for col in NUMERIC_COLS:
            default_val = predictor.numeric_defaults.get(col, 0.0)
            prepared[col] = prepared[col].fillna(default_val).astype("float32")

        pred_vnd = preds_df["predicted_price_vnd"].to_numpy(dtype=float)
        fair_min = preds_df["fair_price_min_vnd"].to_numpy(dtype=float)
        fair_max = preds_df["fair_price_max_vnd"].to_numpy(dtype=float)

        drift_report: DriftReport | None = None
        if reference_profile is not None:
            drift_report = evaluate_drift_dataframe(
                df=prepared,
                reference_profile=reference_profile,
                pred_vnd=pred_vnd,
                fair_min_vnd=fair_min,
                fair_max_vnd=fair_max,
                config=cfg,
                source="batch",
                raw_input_summary=raw_health,
            )

        accuracy = evaluate_accuracy_metrics(
            actual_vnd=gold_df[TARGET_RAW_COL].to_numpy(dtype=float),
            predicted_vnd=pred_vnd,
            fair_min_vnd=fair_min,
            fair_max_vnd=fair_max,
            reference_metrics=baseline_metrics or None,
        )

        alerts = dispatcher.evaluate_and_dispatch(
            drift_report=drift_report,
            config=cfg,
            accuracy_metrics=accuracy,
            baseline_metrics=baseline_metrics,
            raw_input_health=raw_health,
            source="weekly_batch",
        )

        drift_dict = (
            drift_report.to_dict()
            if drift_report is not None
            else {
                "source": "batch",
                "sample_count": len(gold_df),
                "status": "no_reference_profile",
                "feature_drift": {},
                "prediction_drift": {},
                "drifted_features": [],
                "drifted_features_ratio": 0.0,
                "max_feature_psi": 0.0,
                "prediction_psi": 0.0,
                "critical_feature_drifts": [],
                "raw_input_summary": raw_health,
            }
        )

        report: dict[str, Any] = {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gold_dir": str(gold_dir),
            "model_dir": str(model_dir),
            "raw_input_health": raw_health,
            "drift": drift_dict,
            "accuracy": accuracy,
            "baseline_metrics": baseline_metrics,
            "alerts_triggered": [a.to_dict() for a in alerts],
        }

        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        event_logger.log_event(
            event="batch_drift_evaluation",
            level="WARNING" if alerts else "INFO",
            entry_point="weekly_batch",
            request_id=run_id,
            sample_count=len(gold_df),
            drift_status=drift_dict["status"],
            drifted_features_ratio=drift_dict["drifted_features_ratio"],
            prediction_psi=drift_dict["prediction_psi"],
            r2_log=accuracy.get("r2_log"),
            mape_vnd=accuracy.get("mape_vnd"),
            interval_coverage=accuracy.get("interval_coverage"),
            alerts_count=len(alerts),
            report_path=str(out_file),
        )

        return report


def _format_markdown_summary(report: dict[str, Any]) -> str:
    drift = report.get("drift") or {}
    acc = report.get("accuracy") or {}
    raw = report.get("raw_input_health") or {}
    alerts = report.get("alerts_triggered") or []
    lines = [
        "### MLOps Batch Drift & Ground-Truth Evaluation",
        "",
        f"- **Status:** `{drift.get('status', 'unknown')}` | **Samples:** `{raw.get('gold_row_count', 0)}`",
        f"- **Drifted Features Ratio:** `{drift.get('drifted_features_ratio', 0.0):.1%}` | **Prediction PSI:** `{drift.get('prediction_psi', 0.0):.4f}`",
        f"- **Accuracy:** `r2_log={acc.get('r2_log', 'n/a')}`, `mape_vnd={acc.get('mape_vnd', 'n/a')}`, `interval_coverage={acc.get('interval_coverage', 'n/a')}`",
        f"- **Max Unknown Rate:** `{raw.get('max_categorical_unknown_rate', 0.0):.1%}` (`{raw.get('worst_unknown_column', 'n/a')}`)",
        f"- **Alerts Triggered:** `{len(alerts)}`",
    ]
    if alerts:
        lines.append("")
        lines.append("| Alert | Severity | Value | Threshold |")
        lines.append("| --- | --- | --- | --- |")
        for a in alerts:
            lines.append(
                f"| `{a['alert_name']}` | `{a['severity']}` | `{a['metric_value']}` | `{a['threshold']}` |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run weekly batch drift and accuracy evaluation.")
    parser.add_argument("--gold-dir", default=os.getenv("DATALAKE_GOLD_DIR", "./data/features/gold_layer"))
    parser.add_argument("--silver-dir", default=os.getenv("DATALAKE_SILVER_DIR", "./data/processed/silver_layer"))
    parser.add_argument(
        "--model-dir",
        default=os.getenv("SERVING_MODEL_DIR", os.path.join(os.getenv("MODEL_PRICING_DIR", "./models/pricing"), "latest")),
    )
    parser.add_argument("--output", default=os.getenv("MONITORING_BATCH_REPORT_PATH", "data/monitoring/latest_batch_report.json"))
    parser.add_argument("--github-step-summary", default=os.getenv("GITHUB_STEP_SUMMARY"))
    args = parser.parse_args()

    report = run_batch_evaluation(
        gold_dir=args.gold_dir,
        model_dir=args.model_dir,
        silver_dir=args.silver_dir,
        output_path=args.output,
    )
    summary_md = _format_markdown_summary(report)
    print(summary_md)
    if args.github_step_summary:
        Path(args.github_step_summary).open("a", encoding="utf-8").write(summary_md)


if __name__ == "__main__":
    main()
