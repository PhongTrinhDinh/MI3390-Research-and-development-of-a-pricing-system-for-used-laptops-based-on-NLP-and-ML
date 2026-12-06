import os
from dataclasses import dataclass, field


ID_COL = "post_id"
TARGET_RAW_COL = "target_price"
TARGET_LOG_COL = "log_price"

BINARY_COLS: tuple[str, ...] = (
    "has_warranty",
    "has_bundle",
    "is_like_new",
    "is_repaired",
    "is_gpu_inferred",
)

NUMERIC_COLS: tuple[str, ...] = (
    "ram_gb_imputed",
    "ssd_gb_imputed",
    "hdd_gb_imputed",
    "cpu_gen_imputed",
    "screen_size_inch_imputed",
    "seller_sold_count_imputed",
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "canonical_brand",
    "canonical_series",
    "device_category",
    "cpu_vendor",
    "cpu_family",
    "gpu_type",
    "gpu_tier",
    "gpu_family",
    "canonical_resolution",
    "touch_sensitive",
    "origin_type",
    "region_group",
)

FEATURE_COLS: tuple[str, ...] = BINARY_COLS + NUMERIC_COLS + CATEGORICAL_COLS


@dataclass
class OptunaSearchSpace:
    """Hyperparameter search bounds for Bayesian optimization of CatBoostRegressor."""

    iterations: tuple[int, int] = (300, 1500)
    learning_rate: tuple[float, float] = (0.02, 0.2)
    depth: tuple[int, int] = (4, 8)
    l2_leaf_reg: tuple[float, float] = (1.0, 15.0)
    random_strength: tuple[float, float] = (0.1, 5.0)
    bagging_temperature: tuple[float, float] = (0.0, 1.0)
    rsm: tuple[float, float] = (0.7, 1.0)


@dataclass
class TrainingConfig:
    """Configuration for Gold dataset loading, Bayesian tuning, and model output."""

    gold_dir: str = "./data/features/gold_layer"
    model_dir: str = "./models/pricing"
    test_size: float = 0.2
    n_splits: int = 5
    n_trials: int = 25
    early_stopping_rounds: int = 50
    random_state: int = 42
    thread_count: int = -1
    deduplicate_features: bool = True
    search_space: OptunaSearchSpace = field(default_factory=OptunaSearchSpace)

    @classmethod
    def from_env(cls, **overrides) -> "TrainingConfig":
        """Create a TrainingConfig populated from environment variables and optional overrides."""
        defaults = {
            "gold_dir": os.getenv("DATALAKE_GOLD_DIR", "./data/features/gold_layer"),
            "model_dir": os.getenv("MODEL_PRICING_DIR", "./models/pricing"),
        }
        defaults.update(overrides)
        return cls(**defaults)
