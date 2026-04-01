"""Inference module for Amex Default Prediction."""
import joblib
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features import AmexFeatureEngineer


class AmexInference:
    """Inference module for Amex Default Prediction.

    Loads trained models and generates predictions.
    """

    def __init__(
        self,
        models: list[lgb.Booster],
        feature_names: list[str],
        feature_engineer: AmexFeatureEngineer | None = None,
    ):
        self.models = models
        self.feature_names = feature_names
        self.feature_engineer = feature_engineer or AmexFeatureEngineer()

    @classmethod
    def load(cls, model_dir: Path) -> "AmexInference":
        """Load trained models from disk."""
        models = []
        for model_file in sorted(model_dir.glob("model_fold_*.txt")):
            model = lgb.Booster(model_file=str(model_file))
            models.append(model)

        feature_names = joblib.load(model_dir / "feature_names.pkl")

        feat_eng_path = model_dir / "feature_engineer.pkl"
        if feat_eng_path.exists():
            feature_engineer = joblib.load(feat_eng_path)
        else:
            feature_engineer = None

        return cls(models, feature_names, feature_engineer)

    def save(self, model_dir: Path) -> None:
        """Save models to disk."""
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save each fold model
        for i, model in enumerate(self.models):
            model.save_model(str(model_dir / f"model_fold_{i}.txt"))

        # Save feature names
        joblib.dump(self.feature_names, model_dir / "feature_names.pkl")

        # Save feature engineer if available
        if self.feature_engineer is not None:
            joblib.dump(
                self.feature_engineer, model_dir / "feature_engineer.pkl"
            )

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        """Generate predictions using ensemble of models.

        Args:
            X: Feature DataFrame with customer_ID and features

        Returns:
            Array of predicted probabilities
        """
        # Ensure correct column order
        X_array = X.select(self.feature_names).to_numpy()

        # Average predictions from all fold models
        predictions = np.zeros(len(X_array))
        for model in self.models:
            predictions += model.predict(X_array)

        return predictions / len(self.models)

    def predict_features(
        self, raw_df: pl.LazyFrame, labels: pl.DataFrame | None = None
    ) -> pl.DataFrame:
        """Generate predictions from raw data.

        Args:
            raw_df: LazyFrame with raw features
            labels: Optional labels to join

        Returns:
            DataFrame with customer_ID and prediction
        """
        # Engineer features
        features = self.feature_engineer.engineer_features(raw_df)

        # Join with labels if provided
        if labels is not None:
            features = features.join(labels, on="customer_ID", how="left")

        # Collect and predict
        features_df = features.collect()
        predictions = self.predict(features_df)

        return pl.DataFrame(
            {
                "customer_ID": features_df.select("customer_ID"),
                "prediction": predictions,
            }
        )

    def create_submission(
        self,
        predictions: np.ndarray,
        customer_ids: list[str],
        output_path: Path,
    ) -> None:
        """Create submission file in required format."""
        submission = pl.DataFrame(
            {
                "customer_ID": customer_ids,
                "prediction": predictions,
            }
        )

        submission.write_csv(output_path)
        print(f"Submission saved to {output_path}")
