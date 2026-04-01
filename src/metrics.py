"""MGG (Mean Gini + Gini Top 4%) metric implementation."""
import numpy as np
from sklearn.metrics import auc


def _fast_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """AUC calculation using sklearn. Returns value between 0 and 1."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Sort by predicted values descending
    order = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true[order]

    # Calculate AUC using the definition: area under ROC curve
    # For each threshold, compute true positive rate and false positive rate
    n_pos = np.sum(y_true)
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Compute ROC curve points
    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    tpr = tps / n_pos
    fpr = fps / n_neg

    # Add origin point
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])

    return auc(fpr, tpr)


def gini(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Calculate Gini coefficient.

    Gini = 2 * AUC - 1
    """
    auc = _fast_auc(actual, predicted)
    return auc * 2 - 1


def gini_top_4_percent(
    actual: np.ndarray,
    predicted: np.ndarray,
    top_percent: float = 0.04,
) -> float:
    """Calculate Gini for top X% of predictions.

    Measures how well we rank the highest-risk customers.
    Returns capture rate: (default rate in top X%) / (overall default rate)
    """
    n = len(actual)
    n_top = max(1, int(n * top_percent))

    # Get indices of top predictions
    top_indices = np.argsort(predicted)[-n_top:]

    # Actual values for top predictions
    actual_top = actual[top_indices]

    # Default rate in top X%
    top_default_rate = np.mean(actual_top)

    # Overall default rate
    overall_default_rate = np.mean(actual)

    if overall_default_rate == 0:
        return 0.0

    # Capture rate - how much better is top X% vs random
    return top_default_rate / overall_default_rate


def mgg(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Calculate MGG metric: Mean Gini + Gini Top 4%.

    MGG = 0.5 * (Gini + Gini_top4)

    This metric:
    - Favors models that rank well overall (like AUC)
    - Extra weight on correctly identifying top 4% highest-risk customers
    """
    gini_score = gini(actual, predicted)
    gini_top = gini_top_4_percent(actual, predicted)

    return 0.5 * (gini_score + gini_top)


class MGGMetric:
    """MGG metric for use with LightGBM or sklearn.

    Callback-friendly version that tracks MGG during training.
    """

    def __init__(self, top_percent: float = 0.04):
        self.top_percent = top_percent
        self.name = f"MGG@{top_percent:.0%}"

    def __call__(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> tuple[str, float, bool]:
        """Returns: (name, value, higher_is_better)"""
        score = mgg(y_true, y_pred)
        return self.name, score, True  # Higher is better

    def eval(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """Simple eval interface."""
        return mgg(y_true, y_pred)
