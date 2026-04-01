"""LightGBM training module for Amex."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

from src.config import TrainingConfig
from src.metrics import mgg, gini


class AmexModelTrainer:
    """LightGBM trainer for Amex Default Prediction.

    Key design decisions:
    1. Native handling of missing values (LightGBM supports NaN natively)
    2. Use MGG metric for validation (not accuracy!)
    3. Stratified K-Fold to maintain class balance
    4. Feature importance for feature selection
    """

    def __init__(
        self,
        config: TrainingConfig | None = None,
        categorical_features: list[str] | None = None,
    ):
        self.config = config or TrainingConfig()
        self.categorical_features = categorical_features or []
        self.models_: list[lgb.Booster] = []
        self.feature_importance_: pl.DataFrame | None = None
        self.oof_predictions_: np.ndarray | None = None
        self.class_weight_: float | None = None

    def _compute_class_weight(self, y: np.ndarray) -> float:
        """Compute scale_pos_weight for class imbalance."""
        n_neg = np.sum(y == 0)
        n_pos = np.sum(y == 1)
        return n_neg / n_pos if n_pos > 0 else 1.0

    def _get_lgb_params(self, class_weight: float) -> dict:
        """Get LightGBM parameters."""
        return {
            "objective": "binary",
            "metric": "auc",  # Use AUC during training, compute MGG manually
            "boosting_type": "gbdt",
            "n_estimators": self.config.n_estimators,
            "learning_rate": self.config.learning_rate,
            "max_depth": self.config.max_depth,
            "num_leaves": self.config.num_leaves,
            "min_child_samples": self.config.min_child_samples,
            "subsample": self.config.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.config.colsample_bytree,
            "reg_alpha": self.config.reg_alpha,
            "reg_lambda": self.config.reg_lambda,
            "scale_pos_weight": class_weight,
            "random_state": self.config.random_state,
            "verbosity": -1,
            "n_jobs": -1,
        }

    def train(
        self,
        X: pl.DataFrame,
        y: np.ndarray,
        eval_set: Optional[tuple[pl.DataFrame, np.ndarray]] = None,
    ) -> "AmexModelTrainer":
        """Train model with K-Fold cross-validation.

        Args:
            X: Feature DataFrame
            y: Target array
            eval_set: Optional (X_val, y_val) tuple for validation

        Returns:
            self
        """
        # Prepare data - filter to only numeric columns, exclude target
        all_cols = [c for c in X.columns if c not in ("customer_ID", "target")]
        numeric_cols = [c for c in all_cols if X.schema[c] != pl.String]

        # Use pandas to convert to float (handles mixed types better)
        X_pd = X.select(numeric_cols).to_pandas()
        X_array = X_pd.astype(float).values
        feature_names = numeric_cols

        # Compute class weight
        class_weight = self.config.scale_pos_weight
        if class_weight is None:
            class_weight = self._compute_class_weight(y)
        self.class_weight_ = class_weight

        # Initialize storage
        n_samples = len(y)
        self.oof_predictions_ = np.zeros(n_samples)
        self.models_ = []
        feature_importance_sum = np.zeros(len(feature_names))

        # K-Fold CV
        kfold = StratifiedKFold(
            n_splits=self.config.n_folds,
            shuffle=True,
            random_state=self.config.random_state,
        )

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X_array, y)):
            print(f"\n=== Fold {fold + 1}/{self.config.n_folds} ===")

            X_train, X_val = X_array[train_idx], X_array[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Create datasets
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

            # Train
            params = self._get_lgb_params(class_weight)
            model = lgb.train(
                params,
                train_data,
                valid_sets=[train_data, val_data],
                valid_names=["train", "valid"],
                callbacks=[
                    lgb.early_stopping(self.config.early_stopping_rounds),
                    lgb.log_evaluation(100),
                ],
            )

            # Predict OOF
            self.oof_predictions_[val_idx] = model.predict(X_val)

            # Compute MGG for this fold
            fold_mgg = mgg(y_val, self.oof_predictions_[val_idx])
            fold_gini = gini(y_val, self.oof_predictions_[val_idx])
            print(f"Fold {fold + 1} - Gini: {fold_gini:.6f}, MGG: {fold_mgg:.6f}")

            self.models_.append(model)
            feature_importance_sum += model.feature_importance(importance_type="gain")

        # Average feature importance
        importance_df = pl.DataFrame(
            {
                "feature": feature_names,
                "importance": feature_importance_sum / self.config.n_folds,
            }
        ).sort("importance", descending=True)
        self.feature_importance_ = importance_df

        # Overall OOF MGG
        overall_mgg = mgg(y, self.oof_predictions_)
        overall_gini = gini(y, self.oof_predictions_)
        print(f"\n=== Overall OOF - Gini: {overall_gini:.6f}, MGG: {overall_mgg:.6f} ===")

        return self

    def get_feature_importance(self, top_n: int = 50) -> pl.DataFrame:
        """Get top N most important features."""
        if self.feature_importance_ is None:
            raise ValueError("Model not trained yet. Call train() first.")
        return self.feature_importance_.head(top_n)

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        """Generate predictions using ensemble of models."""
        if not self.models_:
            raise ValueError("Model not trained yet. Call train() first.")

        feature_names = self.models_[0].feature_name()
        X_array = X.select(feature_names).to_numpy()

        # Average predictions from all fold models
        predictions = np.zeros(len(X_array))
        for model in self.models_:
            predictions += model.predict(X_array)

        return predictions / len(self.models_)
