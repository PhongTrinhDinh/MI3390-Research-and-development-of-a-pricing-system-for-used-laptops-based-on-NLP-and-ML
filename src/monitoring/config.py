from __future__ import annotations

import os
from dataclasses import dataclass

CRITICAL_FEATURES: tuple[str, ...] = (
    "ram_gb_imputed",
    "ssd_gb_imputed",
    "cpu_gen_imputed",
)

DEFAULT_PSI_WARNING_THRESHOLD = 0.10
DEFAULT_PSI_CRITICAL_THRESHOLD = 0.25
DEFAULT_DRIFTED_FEATURE_PSI_CUTOFF = 0.20
DEFAULT_DRIFTED_FEATURES_RATIO_THRESHOLD = 0.30
DEFAULT_ONLINE_WINDOW_SIZE = 500
DEFAULT_MIN_SAMPLES_FOR_DRIFT = 30
DEFAULT_MIN_R2_LOG = 0.75
DEFAULT_MAX_R2_DROP = 0.08
DEFAULT_MAX_MAPE_VND = 0.35
DEFAULT_MIN_INTERVAL_COVERAGE = 0.65
DEFAULT_RAW_UNKNOWN_RATE_THRESHOLD = 0.25
DEFAULT_RAW_VALIDATION_ERROR_RATE_THRESHOLD = 0.20
DEFAULT_ALERT_COOLDOWN_SECONDS = 300.0
DEFAULT_DRIFT_EVAL_INTERVAL_SECONDS = 30.0
DEFAULT_FEEDBACK_CACHE_SIZE = 5000

RUNBOOK_OPERATIONAL_URL = "docs/runbooks/operational_alerts.md"
RUNBOOK_DRIFT_URL = "docs/runbooks/data_and_concept_drift.md"


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass
class MonitoringConfig:
    """Configuration and symptom-based thresholds for MLOps monitoring and drift detection."""

    psi_warning_threshold: float = DEFAULT_PSI_WARNING_THRESHOLD
    psi_critical_threshold: float = DEFAULT_PSI_CRITICAL_THRESHOLD
    drifted_feature_psi_cutoff: float = DEFAULT_DRIFTED_FEATURE_PSI_CUTOFF
    drifted_features_ratio_threshold: float = DEFAULT_DRIFTED_FEATURES_RATIO_THRESHOLD
    critical_features: tuple[str, ...] = CRITICAL_FEATURES
    online_window_size: int = DEFAULT_ONLINE_WINDOW_SIZE
    min_samples_for_drift: int = DEFAULT_MIN_SAMPLES_FOR_DRIFT
    min_r2_log: float = DEFAULT_MIN_R2_LOG
    max_r2_drop: float = DEFAULT_MAX_R2_DROP
    max_mape_vnd: float = DEFAULT_MAX_MAPE_VND
    min_interval_coverage: float = DEFAULT_MIN_INTERVAL_COVERAGE
    raw_unknown_rate_threshold: float = DEFAULT_RAW_UNKNOWN_RATE_THRESHOLD
    raw_validation_error_rate_threshold: float = DEFAULT_RAW_VALIDATION_ERROR_RATE_THRESHOLD
    alert_cooldown_seconds: float = DEFAULT_ALERT_COOLDOWN_SECONDS
    drift_eval_interval_seconds: float = DEFAULT_DRIFT_EVAL_INTERVAL_SECONDS
    feedback_cache_size: int = DEFAULT_FEEDBACK_CACHE_SIZE
    alert_webhook_url: str | None = None
    access_log_path: str = "logs/serving/access.jsonl"
    inference_log_path: str = "logs/monitoring/inference_events.jsonl"
    drift_alert_log_path: str = "logs/monitoring/drift_and_alerts.jsonl"
    batch_report_path: str = "data/monitoring/latest_batch_report.json"

    @classmethod
    def from_env(cls, **overrides) -> "MonitoringConfig":
        """Build a MonitoringConfig from environment variables with optional overrides."""
        webhook = (os.getenv("ALERT_WEBHOOK_URL") or "").strip() or None
        defaults = {
            "psi_warning_threshold": _env_float("MONITORING_PSI_WARNING", DEFAULT_PSI_WARNING_THRESHOLD),
            "psi_critical_threshold": _env_float("MONITORING_PSI_CRITICAL", DEFAULT_PSI_CRITICAL_THRESHOLD),
            "drifted_feature_psi_cutoff": _env_float(
                "MONITORING_DRIFTED_FEATURE_PSI_CUTOFF", DEFAULT_DRIFTED_FEATURE_PSI_CUTOFF
            ),
            "drifted_features_ratio_threshold": _env_float(
                "MONITORING_DRIFTED_FEATURES_RATIO", DEFAULT_DRIFTED_FEATURES_RATIO_THRESHOLD
            ),
            "online_window_size": _env_int("MONITORING_ONLINE_WINDOW_SIZE", DEFAULT_ONLINE_WINDOW_SIZE),
            "min_samples_for_drift": _env_int("MONITORING_MIN_SAMPLES_FOR_DRIFT", DEFAULT_MIN_SAMPLES_FOR_DRIFT),
            "min_r2_log": _env_float("MONITORING_MIN_R2_LOG", DEFAULT_MIN_R2_LOG),
            "max_r2_drop": _env_float("MONITORING_MAX_R2_DROP", DEFAULT_MAX_R2_DROP),
            "max_mape_vnd": _env_float("MONITORING_MAX_MAPE_VND", DEFAULT_MAX_MAPE_VND),
            "min_interval_coverage": _env_float(
                "MONITORING_MIN_INTERVAL_COVERAGE", DEFAULT_MIN_INTERVAL_COVERAGE
            ),
            "raw_unknown_rate_threshold": _env_float(
                "MONITORING_RAW_UNKNOWN_RATE", DEFAULT_RAW_UNKNOWN_RATE_THRESHOLD
            ),
            "raw_validation_error_rate_threshold": _env_float(
                "MONITORING_RAW_VALIDATION_ERROR_RATE", DEFAULT_RAW_VALIDATION_ERROR_RATE_THRESHOLD
            ),
            "alert_cooldown_seconds": _env_float(
                "MONITORING_ALERT_COOLDOWN_SECONDS", DEFAULT_ALERT_COOLDOWN_SECONDS
            ),
            "drift_eval_interval_seconds": _env_float(
                "MONITORING_DRIFT_INTERVAL_SECONDS", DEFAULT_DRIFT_EVAL_INTERVAL_SECONDS
            ),
            "feedback_cache_size": _env_int("MONITORING_FEEDBACK_CACHE_SIZE", DEFAULT_FEEDBACK_CACHE_SIZE),
            "alert_webhook_url": webhook,
            "access_log_path": os.getenv("SERVING_ACCESS_LOG_PATH", "logs/serving/access.jsonl"),
            "inference_log_path": os.getenv("INFERENCE_LOG_PATH", "logs/monitoring/inference_events.jsonl"),
            "drift_alert_log_path": os.getenv("DRIFT_ALERT_LOG_PATH", "logs/monitoring/drift_and_alerts.jsonl"),
            "batch_report_path": os.getenv(
                "MONITORING_BATCH_REPORT_PATH", "data/monitoring/latest_batch_report.json"
            ),
        }
        defaults.update(overrides)
        return cls(**defaults)
