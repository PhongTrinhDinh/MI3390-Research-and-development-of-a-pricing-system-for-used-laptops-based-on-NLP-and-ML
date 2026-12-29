# Operational Alerts Runbook

Use this runbook when Prometheus or `WebhookAlerter` emits an operational alert for `serving/app.py`.

## Quick Correlation Lookup

Every HTTP request emits a JSONL entry to `logs/serving/access.jsonl` and echoes `X-Request-ID` in response headers. Prediction calls also emit `prediction_id` to `logs/monitoring/inference_events.jsonl`.

```powershell
# Filter failed requests or trace a specific request_id
Select-String -Path logs/serving/access.jsonl -Pattern '"status_class": "5xx"|req_<id>'
```

## ServiceDegradedModelUnloaded

- **Severity:** `page` (`ml_model_loaded == 0` for 1m)
- **Checks:**
  1. Inspect `GET /health` and container startup logs for S3 sync or artifact load errors.
  2. Verify `catboost_model.cbm` and `metadata.json` exist in `models/pricing/latest/` (or `SERVING_MODEL_DIR`).
  3. Confirm `AWS_S3_BUCKET`, `AWS_REGION`, and IAM read permissions if syncing from S3.
- **Mitigation:** Restore the last known good model artifact from `s3://<bucket>/models/pricing/date=<prev>/` and restart the `serving` container.

## LowHttp2xxSuccessRate

- **Severity:** `page` (2xx ratio < 95% or 5xx ratio > 1% over 5m)
- **Checks:**
  1. Separate `4xx` spikes from `5xx`/`503` spikes on the **Operational & System Health** Grafana dashboard.
  2. If `422` dominates, inspect `ml_raw_validation_errors_total` by `error_location` and check whether frontend taxonomy matches `docs/taxonomy_dictionary.json`.
  3. If `5xx` dominates, trace the offending `request_id` across `access.jsonl` and `inference_events.jsonl`.

## HighApiLatencyP99

- **Severity:** `page` (p99 HTTP latency > 1.0s over 5m)
- **Checks:**
  1. Compare `http_request_duration_seconds` against `ml_inference_duration_seconds`.
  2. If inference itself spiked, check `process_cpu_usage_ratio`, `system_cpu_usage_ratio`, and request concurrency (`http_requests_in_progress`).
  3. Scale serving replicas or reduce background CPU contention.

## HighSystemResourceSaturation

- **Severity:** `ticket` (RAM or Disk > 85% for 10m)
- **Checks:**
  1. Check disk usage of `logs/` (rotating JSONL should stay <= 60MB per stream), `data/monitoring/`, and Prometheus TSDB volume.
  2. Inspect `process_resident_memory_bytes` for unbounded growth and verify `FEEDBACK_CACHE_SIZE` / `ONLINE_WINDOW_SIZE` env settings.
