"""Machine learning and verification threshold configuration."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ModelConfig:
    """Hyperparameters and thresholds for scream classification models."""

    primary_model: str = "svm"
    scream_probability_threshold: float = 0.65
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    svm_c: float = 10.0
    svm_kernel: str = "rbf"
    svm_gamma: str = "scale"
    mlp_hidden_layers: Tuple[int, ...] = (128, 64, 32)
    mlp_max_iter: int = 500
    rf_n_estimators: int = 150
    knn_n_neighbors: int = 5
    supported_models: Tuple[str, ...] = field(
        default=("svm", "mlp", "rf", "knn", "hybrid_cnn_svm", "fast_svm", "optimized_ensemble")
    )
