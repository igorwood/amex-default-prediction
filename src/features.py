"""Feature engineering for Amex data using Polars."""
from typing import Literal

import polars as pl
from polars import LazyFrame

from src.config import (
    CATEGORICAL_COLS,
    HIGH_MISSING_COLS,
    DEFAULT_AGGREGATIONS,
    COLUMN_PREFIXES,
)


AggType = Literal[
    "mean", "std", "min", "max", "last", "first", "sum", "count", "trend", "last_minus_first"
]


def _create_agg_expr(col: str, agg_type: AggType) -> pl.Expr:
    """Create a single aggregation expression with numeric casting."""
    # Cast to numeric, coercing errors to null
    numeric_col = pl.col(col).cast(pl.Float64, strict=False)

    if agg_type == "mean":
        return numeric_col.mean().alias(f"{col}_mean")
    elif agg_type == "std":
        return numeric_col.std().alias(f"{col}_std")
    elif agg_type == "min":
        return numeric_col.min().alias(f"{col}_min")
    elif agg_type == "max":
        return numeric_col.max().alias(f"{col}_max")
    elif agg_type == "last":
        return numeric_col.last().alias(f"{col}_last")
    elif agg_type == "first":
        return numeric_col.first().alias(f"{col}_first")
    elif agg_type == "sum":
        return numeric_col.sum().alias(f"{col}_sum")
    elif agg_type == "count":
        return numeric_col.count().alias(f"{col}_count")
    elif agg_type == "trend":
        # Linear trend: (last - first) / count
        return (
            (numeric_col.last() - numeric_col.first())
            / numeric_col.count()
        ).alias(f"{col}_trend")
    elif agg_type == "last_minus_first":
        return (numeric_col.last() - numeric_col.first()).alias(f"{col}_diff")

    raise ValueError(f"Unknown aggregation type: {agg_type}")


def _build_aggregation_exprs(
    columns: list[str],
    agg_types: list[AggType],
) -> list[pl.Expr]:
    """Build aggregation expressions for given columns."""
    exprs = []
    for col in columns:
        for agg_type in agg_types:
            exprs.append(_create_agg_expr(col, agg_type))
    return exprs


class AmexFeatureEngineer:
    """Feature engineering for Amex time-series data.

    Key principles:
    1. Handle missing values naturally in aggregations (Polars skips nulls)
    2. Categorical features: count encoding + last value
    3. Time-based features: trend, recency
    4. Missing value indicators: columns with >50% missing need special handling
    """

    def __init__(
        self,
        categorical_cols: list[str] | None = None,
        high_missing_cols: list[str] | None = None,
        agg_configs: dict[str, list[AggType]] | None = None,
    ):
        self.categorical_cols = set(categorical_cols or CATEGORICAL_COLS)
        self.high_missing_cols = set(high_missing_cols or HIGH_MISSING_COLS)
        self.agg_configs = agg_configs or DEFAULT_AGGREGATIONS

    def engineer_features(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Apply all feature engineering transformations.

        Pipeline:
        1. Sort by customer + statement date
        2. Compute numeric aggregations per customer
        3. Compute categorical aggregations per customer
        4. Add missing value count features
        5. Add time-based features
        """
        # Ensure sorted by customer and statement date
        df = df.sort(["customer_ID", "S_2"])

        # 1. Numeric feature aggregations
        numeric_df = self._aggregate_numeric_features(df)

        # 2. Categorical feature aggregations
        categorical_df = self._aggregate_categorical_features(df)

        # 3. Missing value features (important signal)
        missing_df = self._create_missing_value_features(df)

        # 4. Time-based features
        time_df = self._create_time_features(df)

        # Join all together
        result = numeric_df.join(
            categorical_df, on="customer_ID", how="left"
        ).join(
            missing_df, on="customer_ID", how="left"
        ).join(
            time_df, on="customer_ID", how="left"
        )

        return result

    def _aggregate_numeric_features(self, df: LazyFrame) -> pl.LazyFrame:
        """Aggregate numeric features by customer."""
        all_exprs = []

        # Get actual columns from schema
        schema = df.schema
        all_cols = set(schema.keys())

        # Build aggregations for each prefix
        agg_configs = [
            ("S_", ["mean", "std", "max", "last"]),
            ("P_", ["mean", "last", "trend"]),
            ("D_", ["mean", "max", "last", "count"]),
            ("B_", ["mean", "last", "min"]),
            ("R_", ["mean", "max", "last"]),
        ]

        for prefix, agg_types in agg_configs:
            # Get actual columns with this prefix that exist in data
            # Exclude S_2 which is a date column
            cols = [c for c in all_cols if c.startswith(prefix) and c not in self.categorical_cols and c != "S_2"]
            if cols:
                exprs = _build_aggregation_exprs(cols, agg_types)
                all_exprs.extend(exprs)

        return df.group_by("customer_ID").agg(all_exprs)

    def _aggregate_categorical_features(self, df: LazyFrame) -> pl.LazyFrame:
        """Aggregate categorical features."""
        # Only use columns that exist in the data
        schema = df.schema
        cols = [c for c in self.categorical_cols if c in schema]

        if not cols:
            return df.select(pl.lit(None).alias("dummy")).group_by(pl.lit(0)).agg()

        exprs = []
        for col in cols:
            # Last value
            exprs.append(pl.col(col).last().alias(f"{col}_last"))

        return df.group_by("customer_ID").agg(exprs)

    def _create_missing_value_features(self, df: LazyFrame) -> pl.LazyFrame:
        """Create features from missing value patterns."""
        # Only use columns that exist in the data
        schema = df.schema
        cols = [c for c in self.high_missing_cols if c in schema]

        if not cols:
            return df.select(pl.lit(None).alias("dummy")).group_by(pl.lit(0)).agg()

        exprs = []
        for col in cols:
            # Cast to numeric first (coerce errors to null)
            numeric_col = pl.col(col).cast(pl.Float64, strict=False)
            exprs.append(
                numeric_col.is_null().mean().alias(f"{col}_null_ratio")
            )

        return df.group_by("customer_ID").agg(exprs)

    def _create_time_features(self, df: LazyFrame) -> pl.LazyFrame:
        """Create time-based features from S_2 dates."""
        exprs = [
            pl.col("S_2").count().alias("num_statements"),
            (pl.col("S_2").max() - pl.col("S_2").min()).dt.total_days().alias(
                "statement_span_days"
            ),
        ]

        return df.group_by("customer_ID").agg(exprs)
