from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from src.monitoring.config import (
    RUNBOOK_DRIFT_URL,
    RUNBOOK_OPERATIONAL_URL,
    MonitoringConfig,
)
from src.monitoring.drift_detector import DriftReport
from src.monitoring.structured_logger import JsonlEventLogger
from src.utils.logger import get_logger

logger = get_logger("src.monitoring.alerter")


@dataclass
class AlertEvent:
    """Structured symptom-based alert emitted by online or batch monitoring."""

    alert_name: str
    severity: str  # "page" | "ticket"
    category: str  # "operational" | "raw_input" | "data_drift" | "prediction_drift" | "accuracy"
    message: str
    metric_value: float | None
    threshold: float | None
    runbook_url: str
    source: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_webhook_payload(webhook_url: str, alert: AlertEvent) -> dict[str, Any]:
    low_url = webhook_url.lower()
    prefix = "[PAGE]" if alert.severity == "page" else "[TICKET]"
    summary = (
        f"{prefix} {alert.alert_name} ({alert.source}/{alert.category}): {alert.message}\n"
        f"Value: {alert.metric_value} | Threshold: {alert.threshold}\n"
        f"Runbook: {alert.runbook_url}"
    )
    if "discord.com/api/webhooks" in low_url or "discordapp.com/api/webhooks" in low_url:
        return {"content": summary}
    if "hooks.slack.com" in low_url:
        return {"text": summary}
    return {
        "alert_name": alert.alert_name,
        "severity": alert.severity,
        "category": alert.category,
        "source": alert.source,
        "message": alert.message,
        "metric_value": alert.metric_value,
        "threshold": alert.threshold,
        "runbook_url": alert.runbook_url,
        "timestamp": alert.timestamp,
    }


def _send_webhook_json(webhook_url: str, payload: dict[str, Any], timeout: float = 5.0) -> bool:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": "laptop-mlops-alerter/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        logger.warning("Failed to dispatch alert webhook (%s): %s", alert_url_label(webhook_url), exc)
        return False


def alert_url_label(url: str) -> str:
    """Return a safe host-only label for logging without leaking webhook tokens."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    return parsed.netloc or "configured-webhook"


class WebhookAlerter:
    """Cooldown-deduplicated alert dispatcher writing JSONL logs and optional webhooks."""

    def __init__(
        self,
        webhook_url: str | None = None,
        cooldown_seconds: float = 300.0,
        drift_logger: JsonlEventLogger | None = None,
        on_alert: Callable[[AlertEvent], None] | None = None,
        clock: Callable[[], float] | None = None,
        webhook_sender: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.webhook_url = (webhook_url or "").strip() or None
        self.cooldown_seconds = float(cooldown_seconds)
        self.drift_logger = drift_logger
        self.on_alert = on_alert
        self._clock = clock or time.monotonic
        self._sender = webhook_sender or _send_webhook_json
        self._last_sent: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def dispatch(self, alert: AlertEvent) -> bool:
        """Emit alert if outside cooldown window. Returns True when dispatched."""
        key = (alert.alert_name, alert.source)
        now = self._clock()
        with self._lock:
            last = self._last_sent.get(key)
            if last is not None and (now - last) < self.cooldown_seconds:
                return False
            self._last_sent[key] = now

        if self.drift_logger is not None:
            self.drift_logger.log_event(
                event="monitoring_alert",
                level="ERROR" if alert.severity == "page" else "WARNING",
                **alert.to_dict(),
            )
        if self.on_alert is not None:
            try:
                self.on_alert(alert)
            except Exception as exc:
                logger.warning("Alert callback failed for %s: %s", alert.alert_name, exc)

        if self.webhook_url:
            payload = _format_webhook_payload(self.webhook_url, alert)
            self._sender(self.webhook_url, payload)
        return True

    def evaluate_and_dispatch(
        self,
        drift_report: DriftReport | None,
        config: MonitoringConfig,
        accuracy_metrics: Mapping[str, Any] | None = None,
        baseline_metrics: Mapping[str, Any] | None = None,
        raw_input_health: Mapping[str, Any] | None = None,
        source: str = "batch",
    ) -> list[AlertEvent]:
        """Evaluate drift, raw-input, and accuracy rules and dispatch any triggered alerts."""
        candidates: list[AlertEvent] = []

        if drift_report is not None and drift_report.status != "insufficient_data":
            if drift_report.critical_feature_drifts:
                top_feat = max(
                    drift_report.critical_feature_drifts,
                    key=lambda f: drift_report.feature_drift.get(f, {}).get("psi", 0.0),
                )
                top_psi = float(drift_report.feature_drift.get(top_feat, {}).get("psi", 0.0))
                candidates.append(
                    AlertEvent(
                        alert_name="CriticalFeatureDataDrift",
                        severity="page",
                        category="data_drift",
                        message=f"Critical feature drift detected on {', '.join(drift_report.critical_feature_drifts)}",
                        metric_value=round(top_psi, 4),
                        threshold=config.psi_critical_threshold,
                        runbook_url=RUNBOOK_DRIFT_URL,
                        source=source,
                    )
                )
            elif drift_report.drifted_features_ratio >= config.drifted_features_ratio_threshold:
                candidates.append(
                    AlertEvent(
                        alert_name="CriticalFeatureDataDrift",
                        severity="page",
                        category="data_drift",
                        message=(
                            f"{len(drift_report.drifted_features)} features drifted "
                            f"({drift_report.drifted_features_ratio:.1%} of features)"
                        ),
                        metric_value=round(drift_report.drifted_features_ratio, 4),
                        threshold=config.drifted_features_ratio_threshold,
                        runbook_url=RUNBOOK_DRIFT_URL,
                        source=source,
                    )
                )

            if drift_report.prediction_psi >= config.psi_critical_threshold:
                candidates.append(
                    AlertEvent(
                        alert_name="PredictionDistributionShift",
                        severity="ticket",
                        category="prediction_drift",
                        message=f"Prediction PSI={drift_report.prediction_psi:.4f} exceeded threshold.",
                        metric_value=round(drift_report.prediction_psi, 4),
                        threshold=config.psi_critical_threshold,
                        runbook_url=RUNBOOK_DRIFT_URL,
                        source=source,
                    )
                )

        if raw_input_health:
            max_unknown = float(raw_input_health.get("max_categorical_unknown_rate", 0.0))
            if max_unknown > config.raw_unknown_rate_threshold:
                worst_col = raw_input_health.get("worst_unknown_column", "unknown")
                candidates.append(
                    AlertEvent(
                        alert_name="RawInputValidationOrUnknownSpike",
                        severity="ticket",
                        category="raw_input",
                        message=f"High unknown NLP extraction rate ({max_unknown:.1%}) on '{worst_col}'.",
                        metric_value=round(max_unknown, 4),
                        threshold=config.raw_unknown_rate_threshold,
                        runbook_url=RUNBOOK_DRIFT_URL,
                        source=source,
                    )
                )
            val_err_rate = float(raw_input_health.get("validation_error_rate", 0.0))
            if val_err_rate > config.raw_validation_error_rate_threshold:
                candidates.append(
                    AlertEvent(
                        alert_name="RawInputValidationOrUnknownSpike",
                        severity="ticket",
                        category="raw_input",
                        message=f"High 422 validation error rate ({val_err_rate:.1%}).",
                        metric_value=round(val_err_rate, 4),
                        threshold=config.raw_validation_error_rate_threshold,
                        runbook_url=RUNBOOK_OPERATIONAL_URL,
                        source=source,
                    )
                )

        if accuracy_metrics and int(accuracy_metrics.get("sample_count", 0)) >= config.min_samples_for_drift:
            r2 = accuracy_metrics.get("r2_log")
            if r2 is not None:
                base_r2 = (baseline_metrics or {}).get("r2_log")
                if float(r2) < config.min_r2_log:
                    candidates.append(
                        AlertEvent(
                            alert_name="ModelAccuracyDegradation",
                            severity="page",
                            category="accuracy",
                            message=f"r2_log dropped to {float(r2):.4f} (< {config.min_r2_log}).",
                            metric_value=round(float(r2), 4),
                            threshold=config.min_r2_log,
                            runbook_url=RUNBOOK_DRIFT_URL,
                            source=source,
                        )
                    )
                elif base_r2 is not None and (float(base_r2) - float(r2)) > config.max_r2_drop:
                    drop = float(base_r2) - float(r2)
                    candidates.append(
                        AlertEvent(
                            alert_name="ModelAccuracyDegradation",
                            severity="page",
                            category="accuracy",
                            message=f"r2_log dropped by {drop:.4f} vs baseline {float(base_r2):.4f}.",
                            metric_value=round(drop, 4),
                            threshold=config.max_r2_drop,
                            runbook_url=RUNBOOK_DRIFT_URL,
                            source=source,
                        )
                    )

            mape = accuracy_metrics.get("mape_vnd")
            if mape is not None and float(mape) > config.max_mape_vnd:
                candidates.append(
                    AlertEvent(
                        alert_name="ModelAccuracyDegradation",
                        severity="page",
                        category="accuracy",
                        message=f"mape_vnd rose to {float(mape):.4f} (> {config.max_mape_vnd}).",
                        metric_value=round(float(mape), 4),
                        threshold=config.max_mape_vnd,
                        runbook_url=RUNBOOK_DRIFT_URL,
                        source=source,
                    )
                )

            cov = accuracy_metrics.get("interval_coverage")
            if cov is not None and float(cov) < config.min_interval_coverage:
                candidates.append(
                    AlertEvent(
                        alert_name="ModelAccuracyDegradation",
                        severity="page",
                        category="accuracy",
                        message=f"Fair-price interval coverage dropped to {float(cov):.4f} (< {config.min_interval_coverage}).",
                        metric_value=round(float(cov), 4),
                        threshold=config.min_interval_coverage,
                        runbook_url=RUNBOOK_DRIFT_URL,
                        source=source,
                    )
                )

        dispatched: list[AlertEvent] = []
        for alert in candidates:
            if self.dispatch(alert):
                dispatched.append(alert)
        return dispatched
