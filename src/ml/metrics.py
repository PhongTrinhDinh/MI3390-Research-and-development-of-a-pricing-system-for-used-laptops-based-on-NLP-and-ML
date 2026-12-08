from __future__ import annotations
import numpy as np

def log_to_vnd(y: np.ndarray, smearing_factor: float = 1.0) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    y = np.clip(y, a_min=None, a_max=25)
    return np.clip(np.expm1(y) * float(smearing_factor), a_min=0.0, a_max=None)

def evaluate_prediction(y_true, y_pred, y_raw=None, smearing_factor: float = 1.0) -> dict[str, float]:
    from sklearn.metrics import (
        root_mean_squared_error,
        r2_score,
        mean_absolute_percentage_error,
        mean_absolute_error,
        median_absolute_error,
    )

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    vnd_pred = log_to_vnd(y_pred, smearing_factor=smearing_factor)
    m = {
        'r2_log': float(r2_score(y_true, y_pred)),
        'rmse_log': float(root_mean_squared_error(y_true, y_pred)),
        'mae_log': float(mean_absolute_error(y_true, y_pred))
    }
    if y_raw is not None:
        vnd_true = np.asarray(y_raw, dtype=float)
        rel = np.abs(vnd_pred - vnd_true) / np.clip(vnd_true, 1.0, None)
        m.update({
            'rmse_vnd': float(root_mean_squared_error(vnd_true, vnd_pred)),
            'mae_vnd': float(mean_absolute_error(vnd_true, vnd_pred)),
            'median_ae_vnd': float(median_absolute_error(vnd_true, vnd_pred)),
            'mape_vnd': float(mean_absolute_percentage_error(vnd_true, vnd_pred)),
            'rel_error_p80': float(np.quantile(rel, 0.8)),
        })
        
    return {key: round(val, 6) for key, val in m.items()}