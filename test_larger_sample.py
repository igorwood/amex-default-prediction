"""Test model with larger sample size to evaluate accuracy."""
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

from src.config import AmexDataConfig, TrainingConfig
from src.data_loading import AmexDataLoader
from src.features import AmexFeatureEngineer
from src.train import AmexModelTrainer
from src.metrics import mgg, gini, gini_top_4_percent


def run_larger_sample_test(sample_size: int = 50_000):
    """Test model with larger sample.

    Args:
        sample_size: Number of customers to test (default: 50,000)
    """
    print("=" * 70)
    print(f"LARGER SAMPLE TEST: {sample_size:,} customers")
    print("=" * 70)

    # Config
    data_dir = Path("data")
    config = AmexDataConfig(data_dir=data_dir)
    loader = AmexDataLoader(config)
    feature_engineer = AmexFeatureEngineer()

    # Step 1: Load and process data
    print("\n[1/4] Loading data...")
    start_time = time.time()

    train_lazy = pl.scan_csv(
        data_dir / "train_data.csv",
        try_parse_dates=True,
        low_memory=True,
    )

    # Sample customers
    print(f"    Sampling {sample_size:,} customers...")
    sampled_customers = (
        train_lazy.select(pl.col("customer_ID"))
        .unique()
        .collect()
    )

    if sample_size < len(sampled_customers):
        sampled_customers = sampled_customers.sample(n=sample_size, seed=42)

    train_sampled = train_lazy.filter(
        pl.col("customer_ID").is_in(sampled_customers["customer_ID"])
    )

    # Step 2: Feature engineering
    print("[2/4] Engineering features...")
    features = feature_engineer.engineer_features(train_sampled)

    # Load and join labels
    labels = loader.load_labels()
    feature_customers = features.select(pl.col("customer_ID")).collect()
    labels_filtered = labels.filter(
        pl.col("customer_ID").is_in(feature_customers["customer_ID"].to_list())
    )

    # Collect features first, then join with labels
    features_df = features.collect()
    features_df = features_df.join(labels_filtered, on="customer_ID", how="left")

    load_time = time.time() - start_time
    print(f"    Loaded {len(features_df):,} customers in {load_time:.1f}s")

    # Step 3: Prepare data
    print("\n[3/4] Preparing training data...")

    # Get feature columns - exclude customer_ID, target, and non-numeric columns
    feature_cols = []
    for c in features_df.columns:
        if c in ("customer_ID", "target"):
            continue
        # Only include numeric columns
        if features_df.schema[c] not in (pl.String, pl.Boolean):
            feature_cols.append(c)

    print(f"    Using {len(feature_cols)} numeric features")

    X = features_df.select(feature_cols)
    y = features_df.select("target").to_numpy().flatten()

    print(f"    Samples: {len(X):,}")
    print(f"    Features: {len(feature_cols):,}")
    print(f"    Positive class rate: {y.mean():.2%}")

    # Step 4: Train with K-Fold and evaluate
    print("\n[4/4] Training and evaluating...")

    # Use same config as validation report but with more folds
    train_config = TrainingConfig(
        n_estimators=500,  # More iterations for larger sample
        learning_rate=0.05,
        max_depth=7,
        num_leaves=64,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        n_folds=5,  # 5-fold CV
        early_stopping_rounds=100,
        random_state=42,
    )

    trainer = AmexModelTrainer(train_config)
    trainer.train(X, y)

    # Final evaluation
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    # Overall OOF metrics
    oof_pred = trainer.oof_predictions_
    overall_gini = gini(y, oof_pred)
    overall_gini_top = gini_top_4_percent(y, oof_pred)
    overall_mgg = mgg(y, oof_pred)

    print(f"\n  Overall OOF Metrics ({sample_size:,} customers):")
    print(f"  {'='*40}")
    print(f"  Gini:           {overall_gini:.6f}")
    print(f"  Gini_top4%:     {overall_gini_top:.6f}")
    print(f"  MGG:            {overall_mgg:.6f}")

    # Prediction distribution
    print(f"\n  Prediction Distribution:")
    print(f"  {'='*40}")
    print(f"  Min:     {oof_pred.min():.4f}")
    print(f"  Max:     {oof_pred.max():.4f}")
    print(f"  Mean:    {oof_pred.mean():.4f}")
    print(f"  Median:  {np.median(oof_pred):.4f}")

    # Calibration check
    actual_default_rate = y.mean()
    predicted_default_rate = oof_pred.mean()
    print(f"\n  Calibration Check:")
    print(f"  {'='*40}")
    print(f"  Actual default rate:    {actual_default_rate:.2%}")
    print(f"  Predicted mean rate:   {predicted_default_rate:.2%}")
    print(f"  Calibration error:      {(predicted_default_rate - actual_default_rate):.2%}")

    # Compare with validation report (5,000 samples)
    print("\n" + "=" * 70)
    print("COMPARISON: 5K vs 50K samples")
    print("=" * 70)
    print(f"  {'Metric':<20} {'5K Sample':<15} {'50K Sample':<15} {'Diff':<10}")
    print(f"  {'-'*60}")
    print(f"  {'Gini':<20} {'0.902':<15} {overall_gini:<15.4f} {overall_gini - 0.902:+.4f}")
    print(f"  {'Gini_top4%':<20} {'3.72':<15} {overall_gini_top:<15.4f} {overall_gini_top - 3.72:+.4f}")
    print(f"  {'MGG':<20} {'2.31':<15} {overall_mgg:<15.4f} {overall_mgg - 2.31:+.4f}")

    total_time = time.time() - start_time
    print(f"\n  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")

    return {
        "sample_size": sample_size,
        "gini": overall_gini,
        "gini_top4": overall_gini_top,
        "mgg": overall_mgg,
        "actual_default_rate": actual_default_rate,
        "predicted_default_rate": predicted_default_rate,
    }


if __name__ == "__main__":
    # Test with 200,000 customers (full dataset has 458,913)
    results = run_larger_sample_test(sample_size=200_000)
