from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from src.ml.artifacts import load_model_artifacts
from src.ml.metrics import log_to_vnd
from src.ml.config import BINARY_COLS, NUMERIC_COLS, CATEGORICAL_COLS, FEATURE_COLS

class LaptopPricePredictor:
    def __init__(self, model_dir: str):
        self.model, self.metadata = load_model_artifacts(model_dir)
        schema = self.metadata.get("schema", {})
        self.feature_cols = list(schema.get("feature_cols", FEATURE_COLS))
        self.categorical_cols = set(schema.get("categorical_cols", CATEGORICAL_COLS))
        self.numeric_defaults = {
            str(k): float(v) for k, v in (schema.get("numeric_defaults") or {}).items()
        }
        self.rel_error_p80 = float((self.metadata.get("test_metrics") or {}).get("rel_error_p80", 0.15))
        calibration = self.metadata.get("calibration") or {}
        self.smearing_factor = float(calibration.get("smearing_factor", 1.0))
        self.residual_log_q10 = calibration.get("residual_log_q10")
        self.residual_log_q90 = calibration.get("residual_log_q90")

    def _align(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = "unknown" if col in self.categorical_cols else self.numeric_defaults.get(col, 0.0)
        for col in self.categorical_cols:
            df[col] = df[col].astype("string").fillna("unknown").astype(str) if col in df.columns else "unknown"
        numeric_and_binary = [col for col in (set(BINARY_COLS) | set(NUMERIC_COLS)) if col in df.columns]
        for col in numeric_and_binary:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
        # Mirror dataset.prepare_features without importing sklearn into the serving image
        if "ssd_gb_imputed" in df.columns and "hdd_gb_imputed" in df.columns:
            no_storage = (df["ssd_gb_imputed"] == 0) & (df["hdd_gb_imputed"] == 0)
            df.loc[no_storage, "ssd_gb_imputed"] = np.nan
        for col in numeric_and_binary:
            df[col] = df[col].fillna(self.numeric_defaults.get(col, 0.0)).astype("float32")
        return df[self.feature_cols]

    def _compute_fair_bounds(self, y_log_arr: np.ndarray, vnd_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.residual_log_q10 is not None and self.residual_log_q90 is not None:
            fair_min = log_to_vnd(y_log_arr + float(self.residual_log_q10), smearing_factor=self.smearing_factor)
            fair_max = log_to_vnd(y_log_arr + float(self.residual_log_q90), smearing_factor=self.smearing_factor)
            return fair_min, fair_max
        return vnd_arr * (1 - self.rel_error_p80), vnd_arr * (1 + self.rel_error_p80)

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        df = self._align(pd.DataFrame([features]))
        y_log = float(self.model.predict(df)[0])
        y_arr = np.array([y_log])
        vnd_arr = log_to_vnd(y_arr, smearing_factor=self.smearing_factor)
        fair_min, fair_max = self._compute_fair_bounds(y_arr, vnd_arr)
        return {
            "predicted_log_price": y_log,
            "predicted_price_vnd": float(vnd_arr[0]),
            "fair_price_min_vnd": float(fair_min[0]),
            "fair_price_max_vnd": float(fair_max[0]),
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        aligned = self._align(df)
        y_log = np.asarray(self.model.predict(aligned), dtype=float)
        vnd = log_to_vnd(y_log, smearing_factor=self.smearing_factor)
        fair_min, fair_max = self._compute_fair_bounds(y_log, vnd)
        out = df.copy()
        out["predicted_log_price"] = y_log
        out["predicted_price_vnd"] = vnd
        out["fair_price_min_vnd"] = fair_min
        out["fair_price_max_vnd"] = fair_max
        return out


def run_batch_prediction(
    gold_dir: str = "./data/features/gold_layer",
    model_dir: str | None = None,
    output_path: str = "data/predictions/predictions_latest.parquet",
) -> int:
    """Load Gold parquet, run batch valuation, and write predictions parquet."""
    from pathlib import Path
    from src.ml.dataset import load_gold_dataset

    resolved_model_dir = model_dir or (
        "./models/pricing/latest"
        if Path("./models/pricing/latest/catboost_model.cbm").exists()
        else "./models/pricing"
    )
    df = load_gold_dataset(gold_dir)
    preds_df = pd.DataFrame(LaptopPricePredictor(resolved_model_dir).predict_batch(df)).reset_index(drop=True)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_parquet(out, index=False)
    return len(preds_df)


if __name__ == "__main__":
    import os

    count = run_batch_prediction(
        gold_dir=os.getenv("DATALAKE_GOLD_DIR", "./data/features/gold_layer"),
        model_dir=os.getenv("SERVING_MODEL_DIR"),
        output_path=os.getenv("PREDICTIONS_OUTPUT_PATH", "data/predictions/predictions_latest.parquet"),
    )
    print(f"Predicted target for {count} rows.")