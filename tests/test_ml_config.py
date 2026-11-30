from src.ml.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    FEATURE_COLS,
    ID_COL,
    NUMERIC_COLS,
    TARGET_LOG_COL,
    TARGET_RAW_COL,
    OptunaSearchSpace,
    TrainingConfig,
)


def test_feature_columns_match_gold_layer_contract():
    assert len(BINARY_COLS) == 5
    assert len(NUMERIC_COLS) == 6
    assert len(CATEGORICAL_COLS) == 12
    assert FEATURE_COLS == BINARY_COLS + NUMERIC_COLS + CATEGORICAL_COLS
    assert len(FEATURE_COLS) == 23
    assert ID_COL == "post_id"
    assert TARGET_RAW_COL == "target_price"
    assert TARGET_LOG_COL == "log_price"


def test_training_config_reads_env_defaults(monkeypatch):
    monkeypatch.setenv("DATALAKE_GOLD_DIR", "/tmp/custom_gold")
    monkeypatch.setenv("MODEL_PRICING_DIR", "/tmp/custom_pricing")
    cfg = TrainingConfig.from_env()
    assert cfg.gold_dir == "/tmp/custom_gold"
    assert cfg.model_dir == "/tmp/custom_pricing"
    assert cfg.test_size == 0.2
    assert cfg.n_trials > 0
    assert cfg.n_splits >= 2
    assert cfg.early_stopping_rounds > 0
    assert isinstance(cfg.search_space, OptunaSearchSpace)
