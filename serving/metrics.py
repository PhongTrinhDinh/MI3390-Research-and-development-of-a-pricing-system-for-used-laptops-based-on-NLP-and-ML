from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Mapping

import psutil
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from src.ml.config import NUMERIC_COLS
from src.monitoring.alerter import AlertEvent, WebhookAlerter
from src.monitoring.config import MonitoringConfig
from src.monitoring.drift_detector import (
    DriftReport,
    evaluate_accuracy_metrics,
    evaluate_online_window,
)
from src.monitoring.structured_logger import JsonlEventLogger, create_default_loggers

_HTTP_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_ML_LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
_PRICE_VND_BUCKETS = (
    2_000_000,
    4_000_000,
    6_000_000,
    8_000_000,
    10_000_000,
    12_000_000,
    15_000_000,
    20_000_000,
    25_000_000,
    35_000_000,
    50_000_000,
    75_000_000,
    100_000_000,
    150_000_000,
)
_SPREAD_RATIO_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0)
_NUMERIC_FEATURE_BUCKETS = (0, 2, 4, 8, 10, 12, 14, 16, 24, 32, 64, 128, 256, 512, 1024, 2048)
_ACCURACY_EXPORT_KEYS = ("r2_log", "rmse_log", "mae_vnd", "mape_vnd", "interval_coverage")


def status_class_for(status_code: int) -> str:
    if 100 <= status_code < 600:
        return f"{status_code // 100}xx"
    return "other"


class MonitoringMetrics:
    """Isolated Prometheus metric registry for operational, raw-input, drift, and accuracy telemetry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        # Operational: Latency & Throughput
        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency distribution in seconds.",
            ["method", "route", "status_class"],
            buckets=_HTTP_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.ml_inference_duration_seconds = Histogram(
            "ml_inference_duration_seconds",
            "Pure CatBoost model inference duration in seconds.",
            ["status"],
            buckets=_ML_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.http_requests_total = Counter(
            "http_requests_total",
            "Total HTTP requests handled by FastAPI.",
            ["method", "route", "status_code", "status_class"],
            registry=self.registry,
        )
        self.http_requests_in_progress = Gauge(
            "http_requests_in_progress",
            "Number of HTTP requests currently being processed.",
            ["method", "route"],
            registry=self.registry,
        )

        # Operational: System resources & readiness
        self.system_cpu_usage_ratio = Gauge(
            "system_cpu_usage_ratio",
            "Host CPU utilization ratio in [0, 1].",
            registry=self.registry,
        )
        self.process_cpu_usage_ratio = Gauge(
            "process_cpu_usage_ratio",
            "Current process CPU utilization ratio normalized by CPU count.",
            registry=self.registry,
        )
        self.system_memory_usage_ratio = Gauge(
            "system_memory_usage_ratio",
            "Host RAM utilization ratio in [0, 1].",
            registry=self.registry,
        )
        self.process_resident_memory_bytes = Gauge(
            "process_resident_memory_bytes",
            "Process resident set size (RSS) in bytes.",
            registry=self.registry,
        )
        self.system_disk_usage_ratio = Gauge(
            "system_disk_usage_ratio",
            "Disk usage ratio for model/log mounts in [0, 1].",
            ["mount"],
            registry=self.registry,
        )
        self.ml_model_loaded = Gauge(
            "ml_model_loaded",
            "1 if CatBoost pricing model is loaded and ready, 0 when degraded.",
            ["taxonomy_version"],
            registry=self.registry,
        )
        self.monitoring_alerts_fired_total = Counter(
            "monitoring_alerts_fired_total",
            "Total monitoring alerts dispatched.",
            ["alert_name", "severity", "category"],
            registry=self.registry,
        )

        # ML: Raw Inputs
        self.ml_raw_input_requests_total = Counter(
            "ml_raw_input_requests_total",
            "Count of prediction requests by raw input brand/CPU vendor/region.",
            ["brand", "cpu_vendor_hint", "region_group"],
            registry=self.registry,
        )
        self.ml_raw_input_null_fields_total = Counter(
            "ml_raw_input_null_fields_total",
            "Count of prediction requests omitting optional fields.",
            ["field"],
            registry=self.registry,
        )
        self.ml_raw_validation_errors_total = Counter(
            "ml_raw_validation_errors_total",
            "Count of 422 validation failures grouped by field/rule location.",
            ["error_location"],
            registry=self.registry,
        )

        # ML: Features & Drift
        self.ml_feature_numeric_value = Histogram(
            "ml_feature_numeric_value",
            "Online distribution of numeric Gold features.",
            ["feature"],
            buckets=_NUMERIC_FEATURE_BUCKETS,
            registry=self.registry,
        )
        self.ml_feature_drift_psi = Gauge(
            "ml_feature_drift_psi",
            "Population Stability Index (PSI) per Gold feature against reference profile.",
            ["feature", "feature_type"],
            registry=self.registry,
        )
        self.ml_feature_drift_ks = Gauge(
            "ml_feature_drift_ks",
            "KS statistic (numeric) or JS divergence (categorical/binary) per Gold feature.",
            ["feature", "feature_type"],
            registry=self.registry,
        )
        self.ml_drifted_features_ratio = Gauge(
            "ml_drifted_features_ratio",
            "Fraction of Gold features exceeding the drift PSI cutoff.",
            ["source"],
            registry=self.registry,
        )

        # ML: Predictions & Drift
        self.ml_predicted_price_vnd = Histogram(
            "ml_predicted_price_vnd",
            "Distribution of predicted laptop prices in VND.",
            buckets=_PRICE_VND_BUCKETS,
            registry=self.registry,
        )
        self.ml_fair_price_spread_ratio = Histogram(
            "ml_fair_price_spread_ratio",
            "Relative fair-price range width (fair_max - fair_min) / predicted.",
            buckets=_SPREAD_RATIO_BUCKETS,
            registry=self.registry,
        )
        self.ml_prediction_drift_psi = Gauge(
            "ml_prediction_drift_psi",
            "Population Stability Index (PSI) of predicted prices against reference profile.",
            ["source"],
            registry=self.registry,
        )

        # ML: Accuracy
        self.ml_accuracy_metric = Gauge(
            "ml_accuracy_metric",
            "Accuracy evaluation metric by source (baseline, online_feedback, weekly_batch).",
            ["metric", "source"],
            registry=self.registry,
        )

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)


class MonitoringState:
    """In-memory telemetry state backing /metrics, /api/v1/feedback, and /api/v1/monitoring/summary."""

    def __init__(
        self,
        taxonomy_version: str,
        config: MonitoringConfig | None = None,
        reference_profile: dict[str, Any] | None = None,
        baseline_metrics: Mapping[str, Any] | None = None,
        access_logger: JsonlEventLogger | None = None,
        inference_logger: JsonlEventLogger | None = None,
        drift_logger: JsonlEventLogger | None = None,
    ) -> None:
        self.config = config or MonitoringConfig.from_env()
        self.taxonomy_version = taxonomy_version
        self.started_at = time.monotonic()
        self.metrics = MonitoringMetrics()
        self.reference_profile = reference_profile
        self.baseline_metrics: dict[str, float] = {
            k: float(v)
            for k, v in (baseline_metrics or {}).items()
            if isinstance(v, (int, float))
        }

        if access_logger is None or inference_logger is None or drift_logger is None:
            def_access, def_inf, def_drift = create_default_loggers(
                access_log_path=self.config.access_log_path,
                inference_log_path=self.config.inference_log_path,
                drift_alert_log_path=self.config.drift_alert_log_path,
            )
            self.access_logger = access_logger or def_access
            self.inference_logger = inference_logger or def_inf
            self.drift_logger = drift_logger or def_drift
        else:
            self.access_logger = access_logger
            self.inference_logger = inference_logger
            self.drift_logger = drift_logger

        self.alerter = WebhookAlerter(
            webhook_url=self.config.alert_webhook_url,
            cooldown_seconds=self.config.alert_cooldown_seconds,
            drift_logger=self.drift_logger,
            on_alert=self._on_alert_fired,
        )

        self._lock = threading.Lock()
        self._window: deque[dict[str, Any]] = deque(maxlen=self.config.online_window_size)
        self._prediction_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._feedback_history: deque[dict[str, Any]] = deque(maxlen=self.config.online_window_size)
        self._recent_alerts: deque[dict[str, Any]] = deque(maxlen=50)

        self._total_requests = 0
        self._requests_2xx = 0
        self._requests_4xx = 0
        self._requests_5xx = 0
        self._validation_errors = 0
        self._prediction_attempts = 0
        self._model_loaded = False
        self._last_cpu_ratio = 0.0
        self._last_mem_ratio = 0.0
        self._last_rss_bytes = 0
        self._last_disk_ratios: dict[str, float] = {}
        self._latest_online_drift: DriftReport | None = None
        self._latest_online_accuracy: dict[str, Any] = {}
        self._latest_batch_report: dict[str, Any] = {}
        self._process = psutil.Process(os.getpid())

        # Prime psutil cpu_percent counters so subsequent calls are meaningful.
        try:
            psutil.cpu_percent(interval=None)
            self._process.cpu_percent(interval=None)
        except Exception:
            pass

        self.set_model_loaded(False)
        self._export_accuracy_gauges("baseline", self.baseline_metrics)
        self.load_batch_report(self.config.batch_report_path)
        self.collect_system_metrics()

    def _on_alert_fired(self, alert: AlertEvent) -> None:
        self.metrics.monitoring_alerts_fired_total.labels(
            alert_name=alert.alert_name,
            severity=alert.severity,
            category=alert.category,
        ).inc()
        self._recent_alerts.append(alert.to_dict())

    def set_model_loaded(self, loaded: bool) -> None:
        self._model_loaded = bool(loaded)
        self.metrics.ml_model_loaded.labels(taxonomy_version=self.taxonomy_version).set(1.0 if loaded else 0.0)

    def _export_accuracy_gauges(self, source: str, metrics_map: Mapping[str, Any]) -> None:
        for key in _ACCURACY_EXPORT_KEYS:
            val = metrics_map.get(key)
            if isinstance(val, (int, float)):
                self.metrics.ml_accuracy_metric.labels(metric=key, source=source).set(float(val))

    def load_batch_report(self, report_path: str | Path) -> dict[str, Any] | None:
        path = Path(report_path)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None

        self._latest_batch_report = data
        drift = data.get("drift") or {}
        if "drifted_features_ratio" in drift:
            self.metrics.ml_drifted_features_ratio.labels(source="batch").set(
                float(drift["drifted_features_ratio"])
            )
        if "prediction_psi" in drift:
            self.metrics.ml_prediction_drift_psi.labels(source="batch").set(float(drift["prediction_psi"]))
        if self._latest_online_drift is None or self._latest_online_drift.status == "insufficient_data":
            self._export_feature_drift_gauges(drift.get("feature_drift") or {})
        acc = data.get("accuracy") or {}
        self._export_accuracy_gauges("weekly_batch", acc)
        return data

    def _export_feature_drift_gauges(self, feature_drift: Mapping[str, Mapping[str, Any]]) -> None:
        for feat, info in feature_drift.items():
            ftype = str(info.get("feature_type", "unknown"))
            psi = info.get("psi")
            if isinstance(psi, (int, float)):
                self.metrics.ml_feature_drift_psi.labels(feature=feat, feature_type=ftype).set(float(psi))
            stat = info.get("ks") if ftype == "numeric" else info.get("js_divergence")
            if isinstance(stat, (int, float)):
                self.metrics.ml_feature_drift_ks.labels(feature=feat, feature_type=ftype).set(float(stat))

    def collect_system_metrics(self) -> None:
        try:
            cpu_pct = float(psutil.cpu_percent(interval=None))
            cpu_ratio = max(0.0, min(cpu_pct / 100.0, 1.0))
            self.metrics.system_cpu_usage_ratio.set(cpu_ratio)
            self._last_cpu_ratio = round(cpu_ratio, 4)
        except Exception:
            pass

        try:
            cpu_count = max(psutil.cpu_count() or 1, 1)
            proc_ratio = max(0.0, float(self._process.cpu_percent(interval=None)) / (100.0 * cpu_count))
            self.metrics.process_cpu_usage_ratio.set(proc_ratio)
            rss = int(self._process.memory_info().rss)
            self.metrics.process_resident_memory_bytes.set(rss)
            self._last_rss_bytes = rss
        except Exception:
            pass

        try:
            mem_ratio = max(0.0, min(float(psutil.virtual_memory().percent) / 100.0, 1.0))
            self.metrics.system_memory_usage_ratio.set(mem_ratio)
            self._last_mem_ratio = round(mem_ratio, 4)
        except Exception:
            pass

        mounts = {"model_and_logs": str(Path(".").resolve())}
        for mount_label, target in mounts.items():
            try:
                disk_ratio = max(0.0, min(float(psutil.disk_usage(target).percent) / 100.0, 1.0))
                self.metrics.system_disk_usage_ratio.labels(mount=mount_label).set(disk_ratio)
                self._last_disk_ratios[mount_label] = round(disk_ratio, 4)
            except Exception:
                pass

    def record_http_request(
        self,
        method: str,
        route: str,
        status_code: int,
        latency_seconds: float,
    ) -> None:
        sclass = status_class_for(status_code)
        self.metrics.http_requests_total.labels(
            method=method,
            route=route,
            status_code=str(status_code),
            status_class=sclass,
        ).inc()
        self.metrics.http_request_duration_seconds.labels(
            method=method,
            route=route,
            status_class=sclass,
        ).observe(max(latency_seconds, 0.0))

        with self._lock:
            self._total_requests += 1
            if sclass == "2xx":
                self._requests_2xx += 1
            elif sclass == "4xx":
                self._requests_4xx += 1
            elif sclass == "5xx":
                self._requests_5xx += 1
            if route == "/api/v1/predictions":
                self._prediction_attempts += 1

    def record_validation_error(self, error_location: str) -> None:
        loc = (error_location or "body")[:64]
        self.metrics.ml_raw_validation_errors_total.labels(error_location=loc).inc()
        with self._lock:
            self._validation_errors += 1

    def record_prediction(
        self,
        prediction_id: str,
        request_id: str | None,
        raw_input: dict[str, Any],
        gold_features: dict[str, Any],
        prediction_output: dict[str, int],
        inference_seconds: float,
    ) -> None:
        self.metrics.ml_inference_duration_seconds.labels(status="ok").observe(max(inference_seconds, 0.0))

        brand = str(raw_input.get("brand", "unknown"))
        cpu_vendor = str(gold_features.get("cpu_vendor", "unknown"))
        region = str(raw_input.get("region_group", "other"))
        self.metrics.ml_raw_input_requests_total.labels(
            brand=brand,
            cpu_vendor_hint=cpu_vendor,
            region_group=region,
        ).inc()

        if raw_input.get("series") is None:
            self.metrics.ml_raw_input_null_fields_total.labels(field="series").inc()
        if raw_input.get("cpu_gen") is None:
            self.metrics.ml_raw_input_null_fields_total.labels(field="cpu_gen").inc()

        for col in NUMERIC_COLS:
            val = gold_features.get(col)
            if isinstance(val, (int, float)):
                self.metrics.ml_feature_numeric_value.labels(feature=col).observe(float(val))

        pred_vnd = float(prediction_output["predicted_price_vnd"])
        fair_min = float(prediction_output["fair_price_min_vnd"])
        fair_max = float(prediction_output["fair_price_max_vnd"])
        self.metrics.ml_predicted_price_vnd.observe(pred_vnd)
        if pred_vnd > 0:
            self.metrics.ml_fair_price_spread_ratio.observe(max(0.0, (fair_max - fair_min) / pred_vnd))

        with self._lock:
            self._prediction_cache[prediction_id] = {
                "predicted_price_vnd": int(prediction_output["predicted_price_vnd"]),
                "fair_price_min_vnd": int(prediction_output["fair_price_min_vnd"]),
                "fair_price_max_vnd": int(prediction_output["fair_price_max_vnd"]),
            }
            self._prediction_cache.move_to_end(prediction_id)
            while len(self._prediction_cache) > self.config.feedback_cache_size:
                self._prediction_cache.popitem(last=False)

            self._window.append(
                {
                    "prediction_id": prediction_id,
                    "raw_input": raw_input,
                    "gold_features": gold_features,
                    "predicted_price_vnd": pred_vnd,
                    "fair_price_min_vnd": fair_min,
                    "fair_price_max_vnd": fair_max,
                }
            )
            window_len = len(self._window)

        self.inference_logger.log_event(
            event="ml_prediction",
            request_id=request_id,
            entry_point="online_api",
            prediction_id=prediction_id,
            taxonomy_version=self.taxonomy_version,
            inference_ms=round(inference_seconds * 1000.0, 3),
            raw_input={
                k: raw_input.get(k)
                for k in ("brand", "series", "cpu_tier", "cpu_gen", "gpu_chip", "ram_gb", "ssd_gb", "resolution", "region_group")
            },
            gold_features={
                k: gold_features.get(k)
                for k in (
                    "ram_gb_imputed",
                    "ssd_gb_imputed",
                    "cpu_gen_imputed",
                    "canonical_brand",
                    "canonical_series",
                    "cpu_vendor",
                    "gpu_family",
                )
            },
            prediction=prediction_output,
        )

        # Refresh online drift eagerly once enough samples arrive, and periodically thereafter.
        if (
            self.reference_profile is not None
            and window_len >= self.config.min_samples_for_drift
            and window_len % 10 == 0
        ):
            self.refresh_online_drift()

    def record_prediction_error(self, inference_seconds: float) -> None:
        self.metrics.ml_inference_duration_seconds.labels(status="error").observe(max(inference_seconds, 0.0))

    def record_feedback(
        self,
        prediction_id: str,
        actual_price_vnd: int,
        notes: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            cached = self._prediction_cache.get(prediction_id)
            if cached is None:
                return None

            pred_vnd = int(cached["predicted_price_vnd"])
            fair_min = int(cached["fair_price_min_vnd"])
            fair_max = int(cached["fair_price_max_vnd"])
            abs_err = abs(actual_price_vnd - pred_vnd)
            ape = round(abs_err / max(float(actual_price_vnd), 1.0), 6)
            within_range = fair_min <= actual_price_vnd <= fair_max

            self._feedback_history.append(
                {
                    "actual_price_vnd": float(actual_price_vnd),
                    "predicted_price_vnd": float(pred_vnd),
                    "fair_price_min_vnd": float(fair_min),
                    "fair_price_max_vnd": float(fair_max),
                }
            )
            snapshot = list(self._feedback_history)

        rolling = evaluate_accuracy_metrics(
            actual_vnd=[r["actual_price_vnd"] for r in snapshot],
            predicted_vnd=[r["predicted_price_vnd"] for r in snapshot],
            fair_min_vnd=[r["fair_price_min_vnd"] for r in snapshot],
            fair_max_vnd=[r["fair_price_max_vnd"] for r in snapshot],
            reference_metrics=self.baseline_metrics or None,
        )
        self._latest_online_accuracy = rolling
        self._export_accuracy_gauges("online_feedback", rolling)

        self.inference_logger.log_event(
            event="ml_feedback",
            request_id=request_id,
            entry_point="online_api",
            prediction_id=prediction_id,
            predicted_price_vnd=pred_vnd,
            actual_price_vnd=actual_price_vnd,
            abs_error_vnd=abs_err,
            ape=ape,
            within_fair_range=within_range,
            notes=notes,
        )

        self.alerter.evaluate_and_dispatch(
            drift_report=None,
            config=self.config,
            accuracy_metrics=rolling,
            baseline_metrics=self.baseline_metrics,
            source="online_feedback",
        )

        return {
            "prediction_id": prediction_id,
            "predicted_price_vnd": pred_vnd,
            "actual_price_vnd": actual_price_vnd,
            "abs_error_vnd": abs_err,
            "ape": ape,
            "within_fair_range": within_range,
            "rolling_metrics": rolling,
        }

    def refresh_online_drift(self) -> DriftReport | None:
        if self.reference_profile is None:
            return None
        with self._lock:
            records = list(self._window)
            val_rate = self._validation_errors / max(self._prediction_attempts, 1)

        report = evaluate_online_window(records, self.reference_profile, self.config)
        self._latest_online_drift = report
        if report.status == "insufficient_data":
            return report

        self._export_feature_drift_gauges(report.feature_drift)
        self.metrics.ml_drifted_features_ratio.labels(source="online").set(report.drifted_features_ratio)
        self.metrics.ml_prediction_drift_psi.labels(source="online").set(report.prediction_psi)

        raw_health = {
            "validation_error_rate": round(val_rate, 6),
        }
        self.alerter.evaluate_and_dispatch(
            drift_report=report,
            config=self.config,
            raw_input_health=raw_health,
            source="online",
        )
        if report.status in {"warning", "critical"}:
            self.drift_logger.log_event(
                event="online_drift_snapshot",
                level="WARNING" if report.status == "warning" else "ERROR",
                entry_point="online_api",
                sample_count=report.sample_count,
                status=report.status,
                drifted_features_ratio=report.drifted_features_ratio,
                max_feature_psi=report.max_feature_psi,
                prediction_psi=report.prediction_psi,
                drifted_features=report.drifted_features,
            )
        return report

    def build_summary(self) -> dict[str, Any]:
        with self._lock:
            total = self._total_requests
            r2xx = self._requests_2xx
            r4xx = self._requests_4xx
            r5xx = self._requests_5xx
            val_errs = self._validation_errors
            window_count = len(self._window)
            feedback_count = len(self._feedback_history)
            alerts = list(self._recent_alerts)[-10:]

        rate_2xx = round(r2xx / total, 6) if total > 0 else 1.0
        drift_report = self._latest_online_drift
        batch_drift = (self._latest_batch_report.get("drift") or {}) if self._latest_batch_report else {}

        if drift_report and drift_report.status != "insufficient_data":
            top_features = sorted(
                (
                    {"feature": feat, "psi": info.get("psi", 0.0), "feature_type": info.get("feature_type")}
                    for feat, info in drift_report.feature_drift.items()
                ),
                key=lambda item: float(item["psi"] or 0.0),
                reverse=True,
            )[:5]
            drift_summary = {
                "source": "online",
                "status": drift_report.status,
                "sample_count": drift_report.sample_count,
                "drifted_features_ratio": drift_report.drifted_features_ratio,
                "prediction_psi": drift_report.prediction_psi,
                "top_drifted_features": top_features,
            }
        elif batch_drift:
            top_features = sorted(
                (
                    {"feature": feat, "psi": info.get("psi", 0.0), "feature_type": info.get("feature_type")}
                    for feat, info in (batch_drift.get("feature_drift") or {}).items()
                ),
                key=lambda item: float(item["psi"] or 0.0),
                reverse=True,
            )[:5]
            drift_summary = {
                "source": "batch",
                "status": batch_drift.get("status", "insufficient_data"),
                "sample_count": batch_drift.get("sample_count", 0),
                "drifted_features_ratio": batch_drift.get("drifted_features_ratio", 0.0),
                "prediction_psi": batch_drift.get("prediction_psi", 0.0),
                "top_drifted_features": top_features,
            }
        else:
            drift_summary = {
                "source": "online",
                "status": "insufficient_data",
                "sample_count": window_count,
                "drifted_features_ratio": 0.0,
                "prediction_psi": 0.0,
                "top_drifted_features": [],
            }

        if not self._model_loaded:
            overall = "degraded"
        else:
            overall = str(drift_summary["status"])

        return {
            "status": overall,
            "operational": {
                "uptime_seconds": round(time.monotonic() - self.started_at, 2),
                "model_loaded": self._model_loaded,
                "taxonomy_version": self.taxonomy_version,
                "total_requests": total,
                "requests_2xx": r2xx,
                "requests_4xx": r4xx,
                "requests_5xx": r5xx,
                "success_rate_2xx": rate_2xx,
                "validation_errors_422": val_errs,
                "system_cpu_usage_ratio": self._last_cpu_ratio,
                "system_memory_usage_ratio": self._last_mem_ratio,
                "process_resident_memory_bytes": self._last_rss_bytes,
                "system_disk_usage_ratio": self._last_disk_ratios,
                "online_window_samples": window_count,
                "reference_profile_loaded": self.reference_profile is not None,
            },
            "drift": drift_summary,
            "accuracy": {
                "baseline": self.baseline_metrics,
                "online_feedback": self._latest_online_accuracy,
                "online_feedback_count": feedback_count,
                "weekly_batch": (self._latest_batch_report.get("accuracy") or {}) if self._latest_batch_report else {},
            },
            "recent_alerts": alerts,
        }
