from __future__ import annotations
import argparse, os
from typing import Any
import pandas as pd
from catboost import CatBoostRegressor
from src.ml.config import TrainingConfig, BINARY_COLS, NUMERIC_COLS, CATEGORICAL_COLS, TARGET_LOG_COL, TARGET_RAW_COL, ID_COL, FEATURE_COLS
from src.ml.dataset import load_gold_dataset, split_dataset
from src.ml.tuner import tune_catboost_bayesian
from src.ml.metrics import evaluate_prediction
from src.ml.artifacts import save_model_artifacts
from src.utils.logger import get_logger

logger = get_logger("src.ml.trainer")

def run_training_pipeline(config: TrainingConfig | None = None) -> dict[str, Any]:
    config = config or TrainingConfig.from_env()
    df = load_gold_dataset(config.gold_dir)
    X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = split_dataset(df, config.test_size, config.random_state)
    tuning = tune_catboost_bayesian(X_train, y_train, config)
    params = {**tuning.best_params,
              'iterations': tuning.best_iteration,
              'loss_function': "RMSE",
              'eval_metric': "RMSE",
              'random_seed': config.random_state,
              'allow_writing_files': False,
              'verbose': False,}
    model = CatBoostRegressor(**params)
    model.fit(X_train, y_train, cat_features=list(CATEGORICAL_COLS), verbose=False)
    y_pred_log = model.predict(X_test)
    test_metrics = evaluate_prediction(y_test, y_pred_log, y_raw_test)
    out_dir = os.path.join(config.model_dir, 'latest')
    numeric_defaults = {
        c: 0.0 if pd.isna(v) else float(v)
        for c, v in X_train[list(NUMERIC_COLS)].median().items()
    }
    metadata = {
        'schema': {
            'feature_cols': list(FEATURE_COLS),
            'categorical_cols': list(CATEGORICAL_COLS),
            'numeric_cols': list(NUMERIC_COLS),
            'binary_cols': list(BINARY_COLS),
            'numeric_defaults': numeric_defaults,
        },
        'params': tuning.best_params,
        'best_iteration': tuning.best_iteration,
        'test_metrics': test_metrics,
        'trials_summary': tuning.trials_summary 
    }
    path = save_model_artifacts(model, out_dir, metadata, list(FEATURE_COLS), tuning.trials_summary)
    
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