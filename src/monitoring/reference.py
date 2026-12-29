from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.config import BINARY_COLS, CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, TARGET_LOG_COL

REFERENCE_PROFILE_FILENAME = "reference_profile.json"
REFERENCE_PROFILE_VERSION = "1.0"
_QUANTILE_GRID = np.linspace(0.0, 1.0, 101)
_DECILE_GRID = np.linspace(0.0, 1.0, 11)
_RAW_DISTRIBUTION_COLS: tuple[str, ...] = (
    "canonical_brand",
    "cpu_family",
    "gpu_family",
    "ram_gb_imputed",
    "ssd_gb_imputed",
    "canonical_resolution",
)


def _summarize_numeric(values: np.ndarray | pd.Series) -> dict[str, Any]:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
            "bin_edges": [0.0, 1.0],
            "bin_probs": [1.0],
            "quantile_grid": [0.0, 1.0],
            "quantile_values": [0.0, 0.0],
        }

    raw_edges = np.quantile(arr, _DECILE_GRID)
    unique_edges = np.unique(raw_edges)
    if unique_edges.size < 2:
        val = float(unique_edges[0])
        bin_edges = np.array([val, val + 1e-9], dtype=float)
        bin_probs = np.array([1.0], dtype=float)
    else:
        interior = unique_edges[1:-1]
        bucket_idx = np.searchsorted(interior, arr, side="right")
        counts = np.bincount(bucket_idx, minlength=len(unique_edges) - 1).astype(float)
        bin_edges = unique_edges
        bin_probs = counts / max(float(counts.sum()), 1.0)

    q_vals = np.quantile(arr, _QUANTILE_GRID)
    q25 = float(np.quantile(arr, 0.25))
    q75 = float(np.quantile(arr, 0.75))

    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "iqr": round(float(q75 - q25), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "bin_edges": [round(float(x), 6) for x in bin_edges.tolist()],
        "bin_probs": [round(float(x), 8) for x in bin_probs.tolist()],
        "quantile_grid": [round(float(x), 4) for x in _QUANTILE_GRID.tolist()],
        "quantile_values": [round(float(x), 6) for x in q_vals.tolist()],
    }


def _summarize_categorical(series: pd.Series) -> dict[str, Any]:
    normalized = series.astype("string").fillna("unknown").astype(str)
    total = len(normalized)
    if total == 0:
        return {"count": 0, "probs": {}, "unknown_rate": 0.0}
    vc = normalized.value_counts(dropna=False)
    probs = {str(k): round(float(v) / total, 8) for k, v in vc.items()}
    return {
        "count": int(total),
        "probs": probs,
        "unknown_rate": round(float(probs.get("unknown", 0.0)), 6),
    }


def _summarize_binary(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0)
    normalized = (numeric >= 0.5).astype(int).astype(str)
    return _summarize_categorical(normalized)


def _compute_raw_input_baseline(raw_gold_df: pd.DataFrame) -> dict[str, Any]:
    total = len(raw_gold_df)
    missing_rates: dict[str, float] = {}
    for col in NUMERIC_COLS:
        if col in raw_gold_df.columns and total > 0:
            missing_rates[col] = round(float(pd.to_numeric(raw_gold_df[col], errors="coerce").isna().mean()), 6)
        else:
            missing_rates[col] = 0.0

    unknown_rates: dict[str, float] = {}
    for col in CATEGORICAL_COLS:
        if col in raw_gold_df.columns and total > 0:
            vals = raw_gold_df[col].astype("string").fillna("unknown").astype(str).str.lower()
            unknown_rates[col] = round(float((vals == "unknown").mean()), 6)
        else:
            unknown_rates[col] = 0.0

    distributions: dict[str, dict[str, float]] = {}
    for col in _RAW_DISTRIBUTION_COLS:
        if col in raw_gold_df.columns and total > 0:
            if col in NUMERIC_COLS:
                vals = pd.to_numeric(raw_gold_df[col], errors="coerce").dropna().astype(int).astype(str)
            else:
                vals = raw_gold_df[col].astype("string").fillna("unknown").astype(str)
            vc = vals.value_counts(normalize=True).head(30)
            distributions[col] = {str(k): round(float(v), 6) for k, v in vc.items()}

    return {
        "row_count": int(total),
        "numeric_missing_rates": missing_rates,
        "categorical_unknown_rates": unknown_rates,
        "distributions": distributions,
    }


def build_reference_profile(
    raw_gold_df: pd.DataFrame,
    X_train_prepared: pd.DataFrame,
    y_train_log: pd.Series | np.ndarray,
    y_pred_train_vnd: np.ndarray,
    fair_min_vnd: np.ndarray,
    fair_max_vnd: np.ndarray,
    test_metrics: dict[str, float],
) -> dict[str, Any]:
    """Build a compact JSON reference profile (<30KB) for online and batch drift detection."""
    numeric_profiles: dict[str, Any] = {}
    for col in NUMERIC_COLS:
        if col in X_train_prepared.columns:
            numeric_profiles[col] = _summarize_numeric(X_train_prepared[col])

    categorical_profiles: dict[str, Any] = {}
    for col in CATEGORICAL_COLS:
        if col in X_train_prepared.columns:
            categorical_profiles[col] = _summarize_categorical(X_train_prepared[col])

    binary_profiles: dict[str, Any] = {}
    for col in BINARY_COLS:
        if col in X_train_prepared.columns:
            binary_profiles[col] = _summarize_binary(X_train_prepared[col])

    pred_vnd = np.asarray(y_pred_train_vnd, dtype=float)
    pred_log = np.log1p(np.clip(pred_vnd, 0.0, None))
    fair_min = np.asarray(fair_min_vnd, dtype=float)
    fair_max = np.asarray(fair_max_vnd, dtype=float)
    spread_ratio = (fair_max - fair_min) / np.clip(pred_vnd, 1.0, None)

    y_log_arr = np.asarray(y_train_log, dtype=float)

    return {
        "version": REFERENCE_PROFILE_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": int(len(X_train_prepared)),
        "feature_cols": list(FEATURE_COLS),
        "numeric_cols": list(NUMERIC_COLS),
        "categorical_cols": list(CATEGORICAL_COLS),
        "binary_cols": list(BINARY_COLS),
        "features": {
            "numeric": numeric_profiles,
            "categorical": categorical_profiles,
            "binary": binary_profiles,
        },
        "predictions": {
            "predicted_price_vnd": _summarize_numeric(pred_vnd),
            "predicted_log_price": _summarize_numeric(pred_log),
            "fair_spread_ratio": _summarize_numeric(spread_ratio),
        },
        "target_log_stats": {
            "mean": round(float(np.nanmean(y_log_arr)), 6) if y_log_arr.size else 0.0,
            "std": round(float(np.nanstd(y_log_arr)), 6) if y_log_arr.size else 0.0,
        },
        "raw_input_baseline": _compute_raw_input_baseline(raw_gold_df),
        "baseline_metrics": {k: round(float(v), 6) for k, v in (test_metrics or {}).items()},
    }


def save_reference_profile(profile: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_reference_profile(model_dir: str | Path) -> dict[str, Any] | None:
    """Safely load reference_profile.json if present; return None for legacy model dirs."""
    path = Path(model_dir) / REFERENCE_PROFILE_FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def generate_reference_from_current(
    gold_dir: str,
    model_dir: str,
    output_path: str | None = None,
) -> Path:
    """Generate reference_profile.json from existing Gold Parquet and trained CatBoost artifacts."""
    from src.ml.dataset import load_gold_dataset, prepare_features
    from src.ml.predictor import LaptopPricePredictor

    raw_df = load_gold_dataset(gold_dir)
    predictor = LaptopPricePredictor(model_dir)
    prepared = prepare_features(raw_df)
    for col in NUMERIC_COLS:
        default_val = predictor.numeric_defaults.get(col, 0.0)
        prepared[col] = prepared[col].fillna(default_val).astype("float32")

    preds = predictor.predict_batch(prepared)
    test_metrics = dict((predictor.metadata.get("test_metrics") or {}))

    if TARGET_LOG_COL in raw_df.columns and "interval_coverage" not in test_metrics:
        actual_vnd = np.expm1(np.clip(raw_df[TARGET_LOG_COL].to_numpy(dtype=float), None, 25.0))
        in_range = (
            (actual_vnd >= preds["fair_price_min_vnd"].to_numpy(dtype=float))
            & (actual_vnd <= preds["fair_price_max_vnd"].to_numpy(dtype=float))
        )
        test_metrics["interval_coverage"] = round(float(np.mean(in_range)), 6)

    profile = build_reference_profile(
        raw_gold_df=raw_df,
        X_train_prepared=prepared,
        y_train_log=raw_df[TARGET_LOG_COL],
        y_pred_train_vnd=preds["predicted_price_vnd"].to_numpy(dtype=float),
        fair_min_vnd=preds["fair_price_min_vnd"].to_numpy(dtype=float),
        fair_max_vnd=preds["fair_price_max_vnd"].to_numpy(dtype=float),
        test_metrics=test_metrics,
    )
    target = Path(output_path) if output_path else Path(model_dir) / REFERENCE_PROFILE_FILENAME
    return save_reference_profile(profile, target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or regenerate ML monitoring reference profile.")
    parser.add_argument(
        "--generate-from-current",
        action="store_true",
        help="Generate reference_profile.json from current Gold parquet and trained model.",
    )
    parser.add_argument("--gold-dir", default=os.getenv("DATALAKE_GOLD_DIR", "./data/features/gold_layer"))
    parser.add_argument(
        "--model-dir",
        default=os.getenv("SERVING_MODEL_DIR", os.path.join(os.getenv("MODEL_PRICING_DIR", "./models/pricing"), "latest")),
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if not args.generate_from_current:
        parser.error("Specify --generate-from-current to build reference_profile.json.")

    out_path = generate_reference_from_current(args.gold_dir, args.model_dir, args.output)
    print(f"Generated reference profile at {out_path}")


if __name__ == "__main__":
    main()
