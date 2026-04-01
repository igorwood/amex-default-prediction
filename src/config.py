"""Configuration classes for Amex pipeline."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# Column prefixes by feature category
COLUMN_PREFIXES = {
    "S_": "spend",
    "P_": "payment",
    "D_": "delinquency",
    "B_": "balance",
    "R_": "risk",
}

# Categorical columns identified from EDA
CATEGORICAL_COLS = [
    "B_30",
    "B_38",
    "D_114",
    "D_116",
    "D_117",
    "D_120",
    "D_126",
    "D_63",
    "D_64",
    "D_66",
    "D_68",
]

# High missing columns (>50% missing) - need special handling
HIGH_MISSING_COLS = [
    "D_87",
    "D_88",
    "D_108",
    "D_110",
    "D_111",
    "B_39",
    "D_73",
    "B_42",
]


@dataclass
class AmexDataConfig:
    """Data configuration."""

    data_dir: Path
    train_data: str = "train_data.csv"
    train_labels: str = "train_labels.csv"
    test_data: str = "test_data.csv"
    sample_submission: str = "sample_submission.csv"

    categorical_cols: list[str] = field(default_factory=lambda: CATEGORICAL_COLS)
    high_missing_cols: list[str] = field(default_factory=lambda: HIGH_MISSING_COLS)


AggType = Literal[
    "mean", "std", "min", "max", "last", "first", "sum", "count", "trend", "last_minus_first"
]

# Default aggregation strategies per feature type
DEFAULT_AGGREGATIONS = {
    "spend": ["mean", "std", "max", "last"],
    "payment": ["mean", "last", "trend"],
    "delinquency": ["mean", "max", "last", "count"],
    "balance": ["mean", "last", "min"],
    "risk": ["mean", "max", "last"],
}


@dataclass
class TrainingConfig:
    """LightGBM training configuration."""

    n_estimators: int = 1000
    learning_rate: float = 0.05
    max_depth: int = 7
    num_leaves: int = 64
    min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    n_folds: int = 5
    early_stopping_rounds: int = 100
    random_state: int = 42
    scale_pos_weight: float | None = None  # Computed from data if None
