import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor

from src.ml.artifacts import save_model_artifacts, load_model_artifacts


def test_save_and_load_catboost_artifacts(tmp_path):
    X = pd.DataFrame({"ram_gb_imputed": [8.0, 16.0, 32.0, 16.0], "canonical_brand": ["dell", "apple", "asus", "hp"]})
    y = np.array([15.5, 16.2, 16.8, 15.9])
    model = CatBoostRegressor(iterations=15, depth=3, verbose=False, allow_writing_files=False, random_seed=42)
    model.fit(X, y, cat_features=["canonical_brand"])

    meta = {
        "metrics": {"r2_log": 0.9},
        "feature_cols": ["ram_gb_imputed", "canonical_brand"],
        "categorical_cols": ["canonical_brand"],
    }
    paths = save_model_artifacts(model, str(tmp_path), meta, list(X.columns))

    loaded_model, loaded_meta = load_model_artifacts(str(tmp_path))
    assert loaded_meta["metrics"]["r2_log"] == 0.9
    assert np.allclose(loaded_model.predict(X), model.predict(X))
    assert (tmp_path / "feature_importance.csv").exists()
    assert "model" in paths and "metadata" in paths and "feature_importance" in paths


def test_load_model_artifacts_missing_file_raises(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(Exception):
        load_model_artifacts(str(empty_dir))
