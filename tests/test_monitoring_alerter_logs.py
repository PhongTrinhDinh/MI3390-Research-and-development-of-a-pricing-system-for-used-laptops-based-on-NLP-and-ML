from __future__ import annotations

import json

from src.monitoring.alerter import AlertEvent, WebhookAlerter
from src.monitoring.structured_logger import JsonlEventLogger, bind_log_context


def test_jsonl_logger_writes_valid_json_and_redacts_secrets(tmp_path):
    log_file = tmp_path / "access.jsonl"
    jlog = JsonlEventLogger("test_access", log_file)

    with bind_log_context(request_id="req_abc123", entry_point="online_api"):
        jlog.log_event(
            event="http_request",
            method="POST",
            route="/api/v1/predictions",
            headers={"Authorization": "Bearer super-secret-token", "User-Agent": "pytest"},
            aws_secret_access_key="should-be-hidden",
        )
    jlog.close()

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["request_id"] == "req_abc123"
    assert payload["entry_point"] == "online_api"
    assert payload["headers"]["Authorization"] == "[REDACTED]"
    assert payload["headers"]["User-Agent"] == "pytest"
    assert payload["aws_secret_access_key"] == "[REDACTED]"


def test_webhook_alerter_sends_payload_and_respects_cooldown(tmp_path):
    now = {"t": 100.0}
    sent_payloads: list[tuple[str, dict]] = []
    fired_events: list[AlertEvent] = []

    drift_file = tmp_path / "drift_and_alerts.jsonl"
    drift_log = JsonlEventLogger("test_drift", drift_file)

    alerter = WebhookAlerter(
        webhook_url="https://discord.com/api/webhooks/123/abc",
        cooldown_seconds=300.0,
        drift_logger=drift_log,
        on_alert=lambda ev: fired_events.append(ev),
        clock=lambda: now["t"],
        webhook_sender=lambda url, body: (sent_payloads.append((url, body)) or True),
    )

    alert = AlertEvent(
        alert_name="CriticalFeatureDataDrift",
        severity="page",
        category="data_drift",
        message="PSI exceeded 0.25",
        metric_value=0.42,
        threshold=0.25,
        runbook_url="docs/runbooks/data_and_concept_drift.md",
        source="online",
    )

    assert alerter.dispatch(alert) is True
    # Within cooldown window -> suppressed
    now["t"] = 200.0
    assert alerter.dispatch(alert) is False
    # After cooldown expires -> sent again
    now["t"] = 450.0
    assert alerter.dispatch(alert) is True

    drift_log.close()
    assert len(sent_payloads) == 2
    assert "content" in sent_payloads[0][1]
    assert "docs/runbooks/data_and_concept_drift.md" in sent_payloads[0][1]["content"]
    assert len(fired_events) == 2

    logged_lines = [json.loads(line) for line in drift_file.read_text(encoding="utf-8").splitlines()]
    assert len(logged_lines) == 2
    assert logged_lines[0]["alert_name"] == "CriticalFeatureDataDrift"
