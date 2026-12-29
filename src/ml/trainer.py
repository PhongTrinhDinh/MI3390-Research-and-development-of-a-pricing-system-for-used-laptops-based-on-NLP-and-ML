from __future__ import annotations
import argparse, os
from typing import Any
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from src.ml.config import TrainingConfig, BINARY_COLS, NUMERIC_COLS, CATEGORICAL_COLS, TARGET_LOG_COL, TARGET_RAW_COL, ID_COL, FEATURE_COLS
from src.ml.dataset import load_gold_dataset, split_dataset, impute_numeric_train_test
from src.ml.tuner import tune_catboost_bayesian
from src.ml.metrics import evaluate_prediction, log_to_vnd
from src.ml.artifacts import save_model_artifacts
from src.monitoring.reference import build_reference_profile
from src.utils.logger import get_logger

logger = get_logger("src.ml.trainer")

def run_training_pipeline(config: TrainingConfig | None = None) -> dict[str, Any]:
    config = config or TrainingConfig.from_env()
    df = load_gold_dataset(config.gold_dir)
    X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = split_dataset(
        df, config.test_size, config.random_state, deduplicate=config.deduplicate_features
    )
    tuning = tune_catboost_bayesian(X_train, y_train, config)
    X_train_imp, X_test_imp, numeric_defaults = impute_numeric_train_test(X_train, X_test)

    if tuning.best_oof_pred is not None:
        log_residuals = np.asarray(y_train, dtype=float) - np.asarray(tuning.best_oof_pred, dtype=float)
        smearing_factor = float(np.clip(np.mean(np.exp(np.clip(log_residuals, -5.0, 5.0))), 0.9, 1.25))
        residual_log_q10 = float(np.quantile(log_residuals, 0.10))
        residual_log_q90 = float(np.quantile(log_residuals, 0.90))
    else:
        smearing_factor, residual_log_q10, residual_log_q90 = 1.0, -0.3, 0.3

    params = {**tuning.best_params,
              'iterations': tuning.best_iteration,
              'loss_function': "RMSE",
              'eval_metric': "RMSE",
              'random_seed': config.random_state,
              'thread_count': config.thread_count,
              'allow_writing_files': False,
              'verbose': False,}
    model = CatBoostRegressor(**params)
    model.fit(X_train_imp, y_train, cat_features=list(CATEGORICAL_COLS), verbose=False)
    y_pred_log = np.asarray(model.predict(X_test_imp), dtype=float)
    test_metrics = evaluate_prediction(y_test, y_pred_log, y_raw_test, smearing_factor=smearing_factor)
    test_fair_min = log_to_vnd(y_pred_log + residual_log_q10, smearing_factor=smearing_factor)
    test_fair_max = log_to_vnd(y_pred_log + residual_log_q90, smearing_factor=smearing_factor)
    y_raw_test_arr = np.asarray(y_raw_test, dtype=float)
    if y_raw_test_arr.size > 0:
        in_range = (y_raw_test_arr >= test_fair_min) & (y_raw_test_arr <= test_fair_max)
        test_metrics['interval_coverage'] = round(float(np.mean(in_range)), 6)

    y_pred_train_log = np.asarray(model.predict(X_train_imp), dtype=float)
    y_pred_train_vnd = log_to_vnd(y_pred_train_log, smearing_factor=smearing_factor)
    train_fair_min = log_to_vnd(y_pred_train_log + residual_log_q10, smearing_factor=smearing_factor)
    train_fair_max = log_to_vnd(y_pred_train_log + residual_log_q90, smearing_factor=smearing_factor)
    reference_profile = build_reference_profile(
        raw_gold_df=df,
        X_train_prepared=X_train_imp,
        y_train_log=y_train,
        y_pred_train_vnd=y_pred_train_vnd,
        fair_min_vnd=train_fair_min,
        fair_max_vnd=train_fair_max,
        test_metrics=test_metrics,
    )

    out_dir = os.path.join(config.model_dir, 'latest')
    metadata = {
        'schema': {
            'feature_cols': list(FEATURE_COLS),
            'categorical_cols': list(CATEGORICAL_COLS),
            'numeric_cols': list(NUMERIC_COLS),
            'binary_cols': list(BINARY_COLS),
            'numeric_defaults': numeric_defaults,
        },
        'calibration': {
            'smearing_factor': round(smearing_factor, 6),
            'residual_log_q10': round(residual_log_q10, 6),
            'residual_log_q90': round(residual_log_q90, 6),
        },
        'params': tuning.best_params,
        'best_iteration': tuning.best_iteration,
        'test_metrics': test_metrics,
        'trials_summary': tuning.trials_summary 
    }
    path = save_model_artifacts(
        model,
        out_dir,
        metadata,
        list(FEATURE_COLS),
        tuning.trials_summary,
        reference_profile=reference_profile,
    )
    
    return {
        'status': "SUCCESS",
        'test_metrics': test_metrics,
        'best_cv_rmse_log': tuning.best_cv_rmse_log,
        'best_iteration': tuning.best_iteration,
        'artifacts': path
    }
    
def main():
    # file logging initialized only here, never at import time
    logger = get_logger("src.ml.trainer.cli", log_file="logs/ml/training.log")
    p = argparse.ArgumentParser()
    p.add_argument("--n-trials", type=int, default=25)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--gold-dir", type=str, default=None)
    p.add_argument("--model-dir", type=str, default=None)
    args = p.parse_args()
    cfg = TrainingConfig.from_env()
    if args.n_trials: cfg.n_trials = args.n_trials
    if args.n_splits: cfg.n_splits = args.n_splits
    if args.gold_dir: cfg.gold_dir = args.gold_dir
    if args.model_dir: cfg.model_dir = args.model_dir
    report = run_training_pipeline(cfg)
    logger.info("Training finished: %s", report["status"])

if __name__ == "__main__":
    main()