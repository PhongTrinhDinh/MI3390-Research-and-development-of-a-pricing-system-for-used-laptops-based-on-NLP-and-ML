from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.monitoring.config import MonitoringConfig


@dataclass
class DriftReport:
    """Structured result of covariate, prediction, and raw-input drift evaluation."""

    source: str
    sample_count: int
    status: str  # "insufficient_data" | "healthy" | "warning" | "critical"
    feature_drift: dict[str, dict[str, Any]] = field(default_factory=dict)
    prediction_drift: dict[str, dict[str, Any]] = field(default_factory=dict)
    drifted_features: list[str] = field(default_factory=list)
    drifted_features_ratio: float = 0.0
    max_feature_psi: float = 0.0
    prediction_psi: float = 0.0
    critical_feature_drifts: list[str] = field(default_factory=list)
    raw_input_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_numeric_psi(
    ref_edges: Sequence[float],
    ref_probs: Sequence[float],
    current_values: Sequence[float] | np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index using reference bin edges with open tails."""
    cur = np.asarray(current_values, dtype=float)
    cur = cur[np.isfinite(cur)]
    ref_p = np.asarray(ref_probs, dtype=float)
    edges = np.asarray(ref_edges, dtype=float)

    if cur.size == 0 or ref_p.size == 0:
        return 0.0

    # Capture out-of-range values inside the outermost bins using interior edges only.
    n_bins = ref_p.size
    if n_bins == 1 or edges.size <= 2:
        return 0.0

    interior = np.unique(edges[1:-1])
    if interior.size + 1 != n_bins:
        # Fallback if edges were manually supplied with duplicates
        interior = edges[1:-1]
    bucket_idx = np.searchsorted(interior, cur, side="right")
    bucket_idx = np.clip(bucket_idx, 0, n_bins - 1)
    cur_counts = np.bincount(bucket_idx, minlength=n_bins).astype(float)
    cur_p = cur_counts / max(float(cur_counts.sum()), 1.0)

    ref_safe = np.clip(ref_p, eps, None)
    cur_safe = np.clip(cur_p, eps, None)
    ref_safe = ref_safe / ref_safe.sum()
    cur_safe = cur_safe / cur_safe.sum()

    psi = float(np.sum((cur_safe - ref_safe) * np.log(cur_safe / ref_safe)))
    return round(max(psi, 0.0), 6)


def compute_ks_from_quantiles(
    ref_quantile_grid: Sequence[float],
    ref_quantile_values: Sequence[float],
    current_values: Sequence[float] | np.ndarray,
) -> float:
    """Approximate two-sample KS statistic sup_x |F_ref(x) - F_cur(x)| from stored quantiles."""
    cur = np.asarray(current_values, dtype=float)
    cur = np.sort(cur[np.isfinite(cur)])
    q_grid = np.asarray(ref_quantile_grid, dtype=float)
    q_vals = np.asarray(ref_quantile_values, dtype=float)

    if cur.size == 0 or q_grid.size == 0 or q_vals.size == 0:
        return 0.0

    eval_points = np.unique(np.concatenate([cur, q_vals]))
    cur_cdf = np.searchsorted(cur, eval_points, side="right") / float(cur.size)
    # Right-continuous step CDF from reference quantiles: max grid value where q_val <= x
    ref_idx = np.searchsorted(q_vals, eval_points, side="right") - 1
    ref_cdf = np.where(ref_idx >= 0, q_grid[np.clip(ref_idx, 0, q_grid.size - 1)], 0.0)

    ks = float(np.max(np.abs(cur_cdf - ref_cdf)))
    return round(min(max(ks, 0.0), 1.0), 6)


def _normalize_categorical_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    return str(value)


def compute_categorical_drift(
    ref_probs: Mapping[str, float],
    current_values: Sequence[Any] | pd.Series,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute PSI, normalized Jensen-Shannon divergence, unseen rate, and unknown rate."""
    items = [_normalize_categorical_value(v) for v in current_values]
    total = len(items)
    if total == 0:
        return {"psi": 0.0, "js_divergence": 0.0, "unseen_rate": 0.0, "unknown_rate": 0.0}

    cur_counts: dict[str, int] = {}
    unseen_count = 0
    unknown_count = 0
    for item in items:
        cur_counts[item] = cur_counts.get(item, 0) + 1
        if item not in ref_probs:
            unseen_count += 1
        if item.lower() == "unknown":
            unknown_count += 1

    categories = list(dict.fromkeys(list(ref_probs.keys()) + list(cur_counts.keys())))
    ref_vec = np.array([float(ref_probs.get(c, 0.0)) for c in categories], dtype=float)
    cur_vec = np.array([float(cur_counts.get(c, 0)) / total for c in categories], dtype=float)

    # PSI with smoothing for unseen categories
    ref_psi = np.clip(ref_vec, eps, None)
    cur_psi = np.clip(cur_vec, eps, None)
    ref_psi = ref_psi / ref_psi.sum()
    cur_psi = cur_psi / cur_psi.sum()
    psi = float(np.sum((cur_psi - ref_psi) * np.log(cur_psi / ref_psi)))

    # Normalized Jensen-Shannon divergence in [0, 1] using log base 2
    p = ref_vec / max(float(ref_vec.sum()), eps)
    q = cur_vec / max(float(cur_vec.sum()), eps)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(np.where(p > 0, p * np.log2(np.clip(p, eps, None) / np.clip(m, eps, None)), 0.0)))
    kl_qm = float(np.sum(np.where(q > 0, q * np.log2(np.clip(q, eps, None) / np.clip(m, eps, None)), 0.0)))
    jsd = float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))

    return {
        "psi": round(max(psi, 0.0), 6),
        "js_divergence": round(jsd, 6),
        "unseen_rate": round(unseen_count / total, 6),
        "unknown_rate": round(unknown_count / total, 6),
    }


def evaluate_accuracy_metrics(
    actual_vnd: Sequence[float] | np.ndarray,
    predicted_vnd: Sequence[float] | np.ndarray,
    fair_min_vnd: Sequence[float] | np.ndarray | None = None,
    fair_max_vnd: Sequence[float] | np.ndarray | None = None,
    reference_metrics: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute regression and fair-range coverage metrics purely in numpy."""
    y_true_vnd = np.asarray(actual_vnd, dtype=float)
    y_pred_vnd = np.asarray(predicted_vnd, dtype=float)
    valid = np.isfinite(y_true_vnd) & np.isfinite(y_pred_vnd) & (y_true_vnd > 0)
    if not np.any(valid):
        return {"sample_count": 0}

    y_true_vnd = y_true_vnd[valid]
    y_pred_vnd = np.clip(y_pred_vnd[valid], 0.0, None)
    y_true_log = np.log1p(y_true_vnd)
    y_pred_log = np.log1p(y_pred_vnd)

    diff_log = y_true_log - y_pred_log
    ss_res = float(np.sum(diff_log**2))
    mean_true_log = float(np.mean(y_true_log))
    ss_tot = float(np.sum((y_true_log - mean_true_log) ** 2))
    r2_log = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    diff_vnd = y_pred_vnd - y_true_vnd
    abs_vnd = np.abs(diff_vnd)
    rel = abs_vnd / np.clip(y_true_vnd, 1.0, None)

    metrics: dict[str, Any] = {
        "sample_count": int(y_true_vnd.size),
        "r2_log": round(float(r2_log), 6),
        "rmse_log": round(float(np.sqrt(np.mean(diff_log**2))), 6),
        "mae_log": round(float(np.mean(np.abs(diff_log))), 6),
        "rmse_vnd": round(float(np.sqrt(np.mean(diff_vnd**2))), 6),
        "mae_vnd": round(float(np.mean(abs_vnd)), 6),
        "median_ae_vnd": round(float(np.median(abs_vnd)), 6),
        "mape_vnd": round(float(np.mean(rel)), 6),
        "rel_error_p80": round(float(np.quantile(rel, 0.80)), 6),
    }

    if fair_min_vnd is not None and fair_max_vnd is not None:
        f_min = np.asarray(fair_min_vnd, dtype=float)[valid]
        f_max = np.asarray(fair_max_vnd, dtype=float)[valid]
        in_range = (y_true_vnd >= f_min) & (y_true_vnd <= f_max)
        metrics["interval_coverage"] = round(float(np.mean(in_range)), 6)

    if reference_metrics:
        deltas: dict[str, float] = {}
        for key in ("r2_log", "rmse_log", "mae_vnd", "mape_vnd", "rel_error_p80", "interval_coverage"):
            if key in metrics and key in reference_metrics:
                deltas[f"{key}_delta"] = round(float(metrics[key]) - float(reference_metrics[key]), 6)
        if deltas:
            metrics["deltas"] = deltas

    return metrics


def _determine_overall_status(
    sample_count: int,
    drifted_ratio: float,
    critical_feature_drifts: Sequence[str],
    prediction_psi: float,
    max_feature_psi: float,
    config: MonitoringConfig,
) -> str:
    if sample_count < config.min_samples_for_drift:
        return "insufficient_data"
    if (
        critical_feature_drifts
        or drifted_ratio >= config.drifted_features_ratio_threshold
        or prediction_psi >= config.psi_critical_threshold
    ):
        return "critical"
    if (
        max_feature_psi >= config.psi_warning_threshold
        or prediction_psi >= config.psi_warning_threshold
    ):
        return "warning"
    return "healthy"


def _evaluate_drift_common(
    features_df: pd.DataFrame,
    reference_profile: Mapping[str, Any],
    pred_vnd: Sequence[float] | np.ndarray | None,
    fair_min_vnd: Sequence[float] | np.ndarray | None,
    fair_max_vnd: Sequence[float] | np.ndarray | None,
    config: MonitoringConfig,
    source: str,
    raw_input_summary: dict[str, Any] | None = None,
) -> DriftReport:
    sample_count = len(features_df)
    if sample_count < config.min_samples_for_drift:
        return DriftReport(
            source=source,
            sample_count=sample_count,
            status="insufficient_data",
            raw_input_summary=raw_input_summary or {},
        )

    feature_profiles = reference_profile.get("features") or {}
    feature_drift: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []
    critical_feature_drifts: list[str] = []
    max_feature_psi = 0.0

    for col, spec in (feature_profiles.get("numeric") or {}).items():
        if col not in features_df.columns:
            continue
        vals = pd.to_numeric(features_df[col], errors="coerce").to_numpy(dtype=float)
        psi = compute_numeric_psi(spec.get("bin_edges", []), spec.get("bin_probs", []), vals)
        ks = compute_ks_from_quantiles(spec.get("quantile_grid", []), spec.get("quantile_values", []), vals)
        is_drifted = psi >= config.drifted_feature_psi_cutoff
        feature_drift[col] = {
            "feature_type": "numeric",
            "psi": psi,
            "ks": ks,
            "js_divergence": None,
            "unseen_rate": 0.0,
            "unknown_rate": 0.0,
            "drifted": is_drifted,
            "current_mean": round(float(np.nanmean(vals)), 6) if np.any(np.isfinite(vals)) else 0.0,
            "ref_mean": float(spec.get("mean", 0.0)),
        }
        max_feature_psi = max(max_feature_psi, psi)
        if is_drifted:
            drifted_features.append(col)
        if col in config.critical_features and psi >= config.psi_critical_threshold:
            critical_feature_drifts.append(col)

    for col, spec in (feature_profiles.get("categorical") or {}).items():
        if col not in features_df.columns:
            continue
        res = compute_categorical_drift(spec.get("probs") or {}, features_df[col].tolist())
        psi = res["psi"]
        is_drifted = psi >= config.drifted_feature_psi_cutoff
        feature_drift[col] = {
            "feature_type": "categorical",
            "psi": psi,
            "ks": None,
            "js_divergence": res["js_divergence"],
            "unseen_rate": res["unseen_rate"],
            "unknown_rate": res["unknown_rate"],
            "drifted": is_drifted,
            "ref_unknown_rate": float(spec.get("unknown_rate", 0.0)),
        }
        max_feature_psi = max(max_feature_psi, psi)
        if is_drifted:
            drifted_features.append(col)
        if col in config.critical_features and psi >= config.psi_critical_threshold:
            critical_feature_drifts.append(col)

    for col, spec in (feature_profiles.get("binary") or {}).items():
        if col not in features_df.columns:
            continue
        bin_vals = (
            pd.to_numeric(features_df[col], errors="coerce").fillna(0.0) >= 0.5
        ).astype(int).astype(str).tolist()
        res = compute_categorical_drift(spec.get("probs") or {}, bin_vals)
        psi = res["psi"]
        is_drifted = psi >= config.drifted_feature_psi_cutoff
        feature_drift[col] = {
            "feature_type": "binary",
            "psi": psi,
            "ks": None,
            "js_divergence": res["js_divergence"],
            "unseen_rate": res["unseen_rate"],
            "unknown_rate": 0.0,
            "drifted": is_drifted,
        }
        max_feature_psi = max(max_feature_psi, psi)
        if is_drifted:
            drifted_features.append(col)

    total_evaluated = len(feature_drift)
    drifted_ratio = round(len(drifted_features) / total_evaluated, 6) if total_evaluated else 0.0

    # Prediction drift
    pred_profiles = reference_profile.get("predictions") or {}
    prediction_drift: dict[str, dict[str, Any]] = {}
    prediction_psi = 0.0
    if pred_vnd is not None and len(pred_vnd) > 0:
        p_arr = np.asarray(pred_vnd, dtype=float)
        if "predicted_price_vnd" in pred_profiles:
            spec = pred_profiles["predicted_price_vnd"]
            p_psi = compute_numeric_psi(spec.get("bin_edges", []), spec.get("bin_probs", []), p_arr)
            p_ks = compute_ks_from_quantiles(spec.get("quantile_grid", []), spec.get("quantile_values", []), p_arr)
            prediction_drift["predicted_price_vnd"] = {"psi": p_psi, "ks": p_ks}
            prediction_psi = p_psi
        if "predicted_log_price" in pred_profiles:
            spec = pred_profiles["predicted_log_price"]
            l_arr = np.log1p(np.clip(p_arr, 0.0, None))
            prediction_drift["predicted_log_price"] = {
                "psi": compute_numeric_psi(spec.get("bin_edges", []), spec.get("bin_probs", []), l_arr),
                "ks": compute_ks_from_quantiles(spec.get("quantile_grid", []), spec.get("quantile_values", []), l_arr),
            }
        if fair_min_vnd is not None and fair_max_vnd is not None and "fair_spread_ratio" in pred_profiles:
            spec = pred_profiles["fair_spread_ratio"]
            spread = (np.asarray(fair_max_vnd, dtype=float) - np.asarray(fair_min_vnd, dtype=float)) / np.clip(
                p_arr, 1.0, None
            )
            prediction_drift["fair_spread_ratio"] = {
                "psi": compute_numeric_psi(spec.get("bin_edges", []), spec.get("bin_probs", []), spread),
                "ks": compute_ks_from_quantiles(spec.get("quantile_grid", []), spec.get("quantile_values", []), spread),
            }

    status = _determine_overall_status(
        sample_count=sample_count,
        drifted_ratio=drifted_ratio,
        critical_feature_drifts=critical_feature_drifts,
        prediction_psi=prediction_psi,
        max_feature_psi=max_feature_psi,
        config=config,
    )

    return DriftReport(
        source=source,
        sample_count=sample_count,
        status=status,
        feature_drift=feature_drift,
        prediction_drift=prediction_drift,
        drifted_features=sorted(drifted_features),
        drifted_features_ratio=drifted_ratio,
        max_feature_psi=round(max_feature_psi, 6),
        prediction_psi=round(prediction_psi, 6),
        critical_feature_drifts=sorted(critical_feature_drifts),
        raw_input_summary=raw_input_summary or {},
    )


def evaluate_drift_dataframe(
    df: pd.DataFrame,
    reference_profile: Mapping[str, Any],
    pred_vnd: Sequence[float] | np.ndarray | None = None,
    fair_min_vnd: Sequence[float] | np.ndarray | None = None,
    fair_max_vnd: Sequence[float] | np.ndarray | None = None,
    config: MonitoringConfig | None = None,
    source: str = "batch",
    raw_input_summary: dict[str, Any] | None = None,
) -> DriftReport:
    """Evaluate drift on a DataFrame of Gold-level features and predictions."""
    cfg = config or MonitoringConfig()
    return _evaluate_drift_common(
        features_df=df,
        reference_profile=reference_profile,
        pred_vnd=pred_vnd,
        fair_min_vnd=fair_min_vnd,
        fair_max_vnd=fair_max_vnd,
        config=cfg,
        source=source,
        raw_input_summary=raw_input_summary,
    )


def evaluate_online_window(
    records: Sequence[Mapping[str, Any]],
    reference_profile: Mapping[str, Any],
    config: MonitoringConfig | None = None,
) -> DriftReport:
    """Evaluate drift over an in-memory sliding window of online prediction events.

    Each record should contain:
      - ``gold_features``: dict of 23 Gold features
      - ``predicted_price_vnd``: float
      - ``fair_price_min_vnd``: float (optional)
      - ``fair_price_max_vnd``: float (optional)
      - ``raw_input``: dict (optional)
    """
    cfg = config or MonitoringConfig()
    if not records:
        return DriftReport(source="online", sample_count=0, status="insufficient_data")

    feature_rows = [dict(r.get("gold_features") or {}) for r in records]
    features_df = pd.DataFrame(feature_rows)
    pred_vnd = [float(r["predicted_price_vnd"]) for r in records if "predicted_price_vnd" in r]
    fair_min = [
        float(r["fair_price_min_vnd"])
        for r in records
        if "fair_price_min_vnd" in r and "fair_price_max_vnd" in r
    ]
    fair_max = [
        float(r["fair_price_max_vnd"])
        for r in records
        if "fair_price_min_vnd" in r and "fair_price_max_vnd" in r
    ]

    null_series = sum(1 for r in records if (r.get("raw_input") or {}).get("series") is None)
    null_cpu_gen = sum(1 for r in records if (r.get("raw_input") or {}).get("cpu_gen") is None)
    n = len(records)
    raw_summary = {
        "row_count": n,
        "series_null_rate": round(null_series / n, 6),
        "cpu_gen_null_rate": round(null_cpu_gen / n, 6),
    }

    return _evaluate_drift_common(
        features_df=features_df,
        reference_profile=reference_profile,
        pred_vnd=pred_vnd if len(pred_vnd) == n else None,
        fair_min_vnd=fair_min if len(fair_min) == n else None,
        fair_max_vnd=fair_max if len(fair_max) == n else None,
        config=cfg,
        source="online",
        raw_input_summary=raw_summary,
    )
