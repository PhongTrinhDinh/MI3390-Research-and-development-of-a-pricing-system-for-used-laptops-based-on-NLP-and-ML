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

    def _align(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = "unknown" if col in self.categorical_cols else self.numeric_defaults.get(col, 0.0)
        for col in self.categorical_cols:
            df[col] = df[col].astype("string").fillna("unknown").astype(str) if col in df.columns else "unknown"
        for col in set(BINARY_COLS) | set(NUMERIC_COLS):
            if col in df.columns:
                default_val = self.numeric_defaults.get(col, 0.0)
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val).astype("float32")
        return df[self.feature_cols]

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        df = self._align(pd.DataFrame([features]))
        y_log = float(self.model.predict(df)[0])
        vnd = float(log_to_vnd(np.array([y_log]))[0])
        return {"predicted_log_price": y_log, "predicted_price_vnd": vnd,
                "fair_price_min_vnd": vnd * (1 - self.rel_error_p80),
                "fair_price_max_vnd": vnd * (1 + self.rel_error_p80)}

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        aligned = self._align(df)
        y_log = self.model.predict(aligned)
        vnd = log_to_vnd(np.asarray(y_log, dtype=float))
        out = df.copy()
        out["predicted_log_price"] = y_log
        out["predicted_price_vnd"] = vnd
        out["fair_price_min_vnd"] = vnd * (1 - self.rel_error_p80)
        out["fair_price_max_vnd"] = vnd * (1 + self.rel_error_p80)
        return out