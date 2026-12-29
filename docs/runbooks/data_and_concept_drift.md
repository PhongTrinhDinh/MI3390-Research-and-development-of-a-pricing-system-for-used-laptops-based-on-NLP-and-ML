# Data & Concept Drift Runbook

Use this runbook when `CriticalFeatureDataDrift`, `RawInputValidationOrUnknownSpike`, `PredictionDistributionShift`, or `ModelAccuracyDegradation` fires.

## 1. Triage Root Cause (3 Distinct Buckets)

Check `data/monitoring/latest_batch_report.json` and `logs/monitoring/drift_and_alerts.jsonl` first:

1. **Scraper / NLP Extraction Breakage (Upstream Data Bug)**
   - Symptom: Sudden jump in `raw_input_health.categorical_unknown_rates` or `numeric_missing_rates`, or sharp change in `outlier_filtered_rate` between Silver and Gold.
   - Action: Inspect recent Chợ Tốt HTML/API payload changes in `crawler/` and regex extraction rules in `src/data_pipeline/silver_layer.py`. Do **not** retrain CatBoost on corrupted features.

2. **New Hardware / Taxonomy Lag**
   - Symptom: High `unseen_rate` or `422` validation errors on `cpu_tier`, `gpu_chip`, `series`, or `ram_gb` (e.g., new Apple M4 / RTX 50-series / Core Ultra chips).
   - Action: Update `docs/taxonomy_dictionary.json`, verify `tests/test_taxonomy_resolver.py` and `tests/test_serving_spa.py`, re-run Silver/Gold ETL, then retrain.

3. **Genuine Market / Concept Drift**
   - Symptom: Raw extraction health looks normal, yet feature PSI >= 0.25 on `ram_gb_imputed` / `ssd_gb_imputed` / `cpu_gen_imputed`, prediction PSI >= 0.25, or accuracy metrics degrade (`r2_log < 0.75`, `mape_vnd > 0.35`, `interval_coverage < 0.65`).
   - Action: Run full training pipeline (`python -m src.ml.trainer`), verify the new model beats the previous model on holdout `r2_log`, `mape_vnd`, and `interval_coverage`, and promote the new `models/pricing/latest/` artifacts including the refreshed `reference_profile.json`.

## 2. Alert-Specific Checklist

### CriticalFeatureDataDrift
- Check top drifted features in Grafana (`ml_feature_drift_psi`) or `GET /api/v1/monitoring/summary`.
- Distinguish synthetic/QA load spikes (e.g., repeated MacBook M3 Max requests) from organic traffic shifts in `logs/monitoring/inference_events.jsonl`.

### RawInputValidationOrUnknownSpike
- Check `ml_raw_validation_errors_total` by `error_location` (online) or `worst_unknown_column` (batch).
- Fix client cascading filters or NLP taxonomy mappings before triggering retraining.

### PredictionDistributionShift
- Check `ml_predicted_price_vnd` histogram percentiles (p10/p50/p90) and `ml_fair_price_spread_ratio`.
- Confirm whether upstream feature drift explains the output shift or if calibration (`smearing_factor`, `residual_log_q10/q90`) needs refreshing.

### ModelAccuracyDegradation
- Compare `ml_accuracy_metric{source="weekly_batch"}` and `ml_accuracy_metric{source="online_feedback"}` against `source="baseline"`.
- If `interval_coverage < 0.65`, recalibrate residual quantiles during the next retrain cycle.
