"""Main pipeline orchestration for Amex Default Prediction."""
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from src.config import AmexDataConfig, TrainingConfig
from src.data_loading import AmexDataLoader
from src.features import AmexFeatureEngineer
from src.train import AmexModelTrainer
from src.inference import AmexInference


@dataclass
class PipelineConfig:
    """Pipeline configuration."""

    data_dir: Path
    output_dir: Path
    n_folds: int = 5
    batch_size: int = 50000
    random_state: int = 42


class AmexPipeline:
    """Main pipeline orchestrator.

    Coordinates data loading, feature engineering, training, and inference.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.data_loader = AmexDataLoader(AmexDataConfig(data_dir=config.data_dir))
        self.feature_engineer = AmexFeatureEngineer()
        self.trainer = AmexModelTrainer(TrainingConfig(n_folds=config.n_folds))
        self.inference: AmexInference | None = None

    def run_feature_engineering(
        self, sample_size: int | None = None
    ) -> pl.DataFrame:
        """Run feature engineering on training data.

        Args:
            sample_size: If set, only process this many customers (for testing)

        Returns:
            DataFrame with engineered features and labels
        """
        print("Loading training data (lazy)...")
        train_lazy = pl.scan_csv(
            self.config.data_dir / "train_data.csv",
            try_parse_dates=True,
        )

        if sample_size:
            # Get sample of customer IDs
            customer_ids = (
                train_lazy.select(pl.col("customer_ID"))
                .unique()
                .head(sample_size)
                .collect()
            )
            train_lazy = train_lazy.filter(
                pl.col("customer_ID").is_in(customer_ids["customer_ID"])
            )

        print("Engineering features...")
        features = self.feature_engineer.engineer_features(train_lazy)

        # Join with labels
        print("Joining with labels...")
        labels = self.data_loader.load_labels()

        # Filter labels to only customers in our feature set
        feature_customers = features.select(pl.col("customer_ID")).collect()
        labels_filtered = labels.filter(
            pl.col("customer_ID").is_in(feature_customers["customer_ID"])
        )

        features = features.join(labels_filtered, on="customer_ID", how="left")

        return features.collect()

    def run_training(self, features: pl.DataFrame) -> None:
        """Train models with K-Fold CV.

        Args:
            features: DataFrame with engineered features and target
        """
        print("Preparing training data...")
        feature_cols = [c for c in features.columns if c not in ["customer_ID", "target"]]

        X = features.select(feature_cols)
        y = features.select("target").to_numpy().flatten()

        print(f"Training on {len(X)} samples with {len(feature_cols)} features...")

        self.trainer.train(X, y)

        # Save models
        print("Saving models...")
        self._save_models()

    def run_inference(
        self,
        test_data_path: Path,
        output_path: Path,
        sample_size: int | None = None,
    ) -> None:
        """Run inference on test data.

        Args:
            test_data_path: Path to test data CSV
            output_path: Path to save submission CSV
            sample_size: If set, only process this many customers (for testing)
        """
        if self.inference is None:
            model_dir = self.config.output_dir / "models"
            self.inference = AmexInference.load(model_dir)

        print("Loading test data (lazy)...")
        test_lazy = pl.scan_csv(
            test_data_path,
            try_parse_dates=True,
        )

        if sample_size:
            customer_ids = (
                test_lazy.select(pl.col("customer_ID"))
                .unique()
                .head(sample_size)
                .collect()
            )
            test_lazy = test_lazy.filter(
                pl.col("customer_ID").is_in(customer_ids["customer_ID"])
            )

        print("Engineering features and predicting...")
        predictions_df = self.inference.predict_features(test_lazy)

        # Create submission
        self.inference.create_submission(
            predictions=predictions_df["prediction"].to_numpy(),
            customer_ids=predictions_df["customer_ID"].to_list(),
            output_path=output_path,
        )

    def _save_models(self) -> None:
        """Save trained models to disk."""
        model_dir = self.config.output_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save inference object
        feature_names = [c for c in self.trainer.feature_importance_["feature"]]
        self.inference = AmexInference(
            models=self.trainer.models_,
            feature_names=feature_names,
            feature_engineer=self.feature_engineer,
        )
        self.inference.save(model_dir)

        # Save feature importance
        self.trainer.feature_importance_.write_csv(
            model_dir / "feature_importance.csv"
        )

        print(f"Models saved to {model_dir}")


def main():
    """Entry point."""
    config = PipelineConfig(
        data_dir=Path("data"),
        output_dir=Path("output"),
        n_folds=5,
    )

    pipeline = AmexPipeline(config)

    # Step 1: Feature Engineering (using sample for quick test)
    print("=" * 60)
    print("STEP 1: Feature Engineering")
    print("=" * 60)
    features = pipeline.run_feature_engineering(sample_size=10000)
    print(f"Feature shape: {features.shape}")

    # Step 2: Training
    print("\n" + "=" * 60)
    print("STEP 2: Training")
    print("=" * 60)
    pipeline.run_training(features)

    # Step 3: Inference
    print("\n" + "=" * 60)
    print("STEP 3: Inference")
    print("=" * 60)
    pipeline.run_inference(
        Path("data/test_data.csv"),
        Path("output/submission.csv"),
        sample_size=5000,  # Small sample for quick test
    )

    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
