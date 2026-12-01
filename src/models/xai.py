"""Explainable AI (XAI) feature attribution for scream detection transparency."""

from typing import Any, List, Tuple
import numpy as np
from sklearn.inspection import permutation_importance


def compute_global_feature_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 5,
    random_state: int = 42,
    top_k: int = 15,
) -> List[Tuple[str, float]]:
    """Compute top-k permutation feature importances for global model interpretability."""
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=1
    )
    importances = result.importances_mean
    pairs = list(zip(feature_names, [float(v) for v in importances]))
    pairs.sort(key=lambda item: abs(item[1]), reverse=True)
    return pairs[:top_k]


def explain_single_prediction(
    model: Any,
    feature_vector: np.ndarray,
    feature_names: List[str],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Estimate per-sample feature contributions via standardized z-score magnitude."""
    scaler = model.named_steps.get("scaler") if hasattr(model, "named_steps") else None
    if scaler is not None and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
        z = (feature_vector - scaler.mean_) / (scaler.scale_ + 1e-8)
    else:
        z = feature_vector

    pairs = list(zip(feature_names, [float(v) for v in z]))
    pairs.sort(key=lambda item: abs(item[1]), reverse=True)
    return pairs[:top_k]
