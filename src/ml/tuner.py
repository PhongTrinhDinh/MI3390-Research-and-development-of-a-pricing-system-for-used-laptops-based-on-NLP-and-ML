from __future__ import annotations
import time
from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
import optuna
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import root_mean_squared_error

from src.ml.config import CATEGORICAL_COLS, NUMERIC_COLS, OptunaSearchSpace, TrainingConfig
from src.ml.dataset import impute_numeric_train_test

@dataclass
class TuningResult:
    best_params: dict[str, Any]
    best_cv_rmse_log: float
    best_iteration: int
    n_trials: int
    study_duration_sec: float
    trials_summary: list[dict[str, Any]]
    best_oof_pred: np.ndarray | None = None
    
def tune_catboost_bayesian(X, y, config: TrainingConfig, cat_features=None) -> TuningResult:
    if cat_features is None:
        cat_features = [c for c in CATEGORICAL_COLS if c in X.columns]
    num_cols = tuple(c for c in NUMERIC_COLS if c in X.columns)
    if len(X) < config.n_splits:
        raise ValueError(f"n_splits={config.n_splits} exceeds rows={len(X)}")
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best_state: dict[str, Any] = {"score": float("inf"), "oof": None}
    
    def objective(trial):
        params = {
            'iterations': trial.suggest_int('iterations', *config.search_space.iterations),
            'learning_rate': trial.suggest_float('learning_rate', *config.search_space.learning_rate, log=True),
            'depth': trial.suggest_int('depth', *config.search_space.depth),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', *config.search_space.l2_leaf_reg, log=True),
            'random_strength': trial.suggest_float('random_strength', *config.search_space.random_strength),
            'bagging_temperature': trial.suggest_float('bagging_temperature', *config.search_space.bagging_temperature),
            'rsm': trial.suggest_float('rsm', *config.search_space.rsm),
            'loss_function': "RMSE",
            'eval_metric': "RMSE",
            'random_seed': config.random_state,
            'thread_count': config.thread_count,
            'use_best_model': True,
            'allow_writing_files': False,
            'verbose': False,
        }
        kf = KFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_state)
        oof = np.zeros(len(X))
        iters = []
        for tr_idx, val_idx in kf.split(X):
            X_tr, X_val, _ = impute_numeric_train_test(X.iloc[tr_idx], X.iloc[val_idx], numeric_cols=num_cols)
            model = CatBoostRegressor(**params)
            model.fit(X_tr, y.iloc[tr_idx], cat_features=cat_features, eval_set=(X_val, y.iloc[val_idx]), early_stopping_rounds=config.early_stopping_rounds, verbose=False)
            oof[val_idx] = model.predict(X_val)
            best_iter = getattr(model, 'best_iteration_', None)
            iters.append((best_iter + 1) if best_iter is not None else 1)
        trial.set_user_attr('best_iteration', int(np.median(iters)))
        score = float(root_mean_squared_error(y, oof))
        if score < best_state["score"]:
            best_state["score"] = score
            best_state["oof"] = oof.copy()
        return score
    
    start = time.time()
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=config.random_state))
    study.optimize(objective, n_trials=config.n_trials, show_progress_bar=False)
    best = study.best_trial
    summary = [{'params': t.params, 'value': t.value, 'best_iteration': t.user_attrs.get('best_iteration')} for t in study.trials]
    
    return TuningResult(
        best_params=best.params,
        best_cv_rmse_log=float(best.value),
        best_iteration=int(best.user_attrs.get('best_iteration', 1)),
        n_trials=config.n_trials,
        study_duration_sec=round(time.time() - start, 3),
        trials_summary=summary,
        best_oof_pred=best_state["oof"],
    )