"""Memory-efficient data loading using Polars LazyFrame."""
from pathlib import Path
from typing import Iterator

import polars as pl

from src.config import AmexDataConfig


class AmexDataLoader:
    """Memory-efficient data loader using Polars LazyFrame.

    Strategy:
    1. Use scan_csv for lazy loading with predicate pushdown
    2. Process customers in batches to avoid memory issues
    3. Convert to cached format (parquet) for repeated runs
    """

    def __init__(self, config: AmexDataConfig):
        self.config = config
        self._categorical_cols = config.categorical_cols

    def scan_lazy(self, filepath: Path) -> pl.LazyFrame:
        """Create lazy frame without loading data into memory."""
        return pl.scan_csv(
            filepath,
            try_parse_dates=True,
            low_memory=True,
        )

    def get_customer_batches(
        self,
        lazy_df: pl.LazyFrame,
        batch_size: int = 50000,
    ) -> Iterator[pl.DataFrame]:
        """Yield customers in batches.

        For Amex: ~458K customers, 13 statements each.
        Processing 50K customers at a time = ~650K rows per batch.
        """
        # Get unique customer IDs (streaming)
        customer_ids = lazy_df.select(pl.col("customer_ID")).unique()

        offset = 0
        while True:
            batch_ids = customer_ids.slice(offset, batch_size).collect()
            if batch_ids.is_empty():
                break

            # Filter to batch customers and collect
            batch_df = lazy_df.filter(
                pl.col("customer_ID").is_in(batch_ids["customer_ID"])
            ).collect()

            yield batch_df
            offset += batch_size

    def load_labels(self) -> pl.DataFrame:
        """Load labels (small file, ~30MB)."""
        return pl.read_csv(self.config.data_dir / self.config.train_labels)

    def load_labels_lazy(self) -> pl.LazyFrame:
        """Create lazy frame for labels."""
        return pl.scan_csv(self.config.data_dir / self.config.train_labels)

    def load_sample_submission(self) -> pl.DataFrame:
        """Load sample submission format."""
        return pl.read_csv(self.config.data_dir / self.config.sample_submission)

    def get_schema(self, filepath: Path) -> dict[str, pl.DataType]:
        """Get schema without loading data."""
        return self.scan_lazy(filepath).schema

    def get_row_count(self, filepath: Path) -> int:
        """Get row count without loading data."""
        return (
            self.scan_lazy(filepath)
            .select(pl.len())
            .collect()
            .item()
        )

    def get_customer_count(self, filepath: Path) -> int:
        """Get unique customer count."""
        return (
            self.scan_lazy(filepath)
            .select(pl.col("customer_ID").n_unique())
            .collect()
            .item()
        )
