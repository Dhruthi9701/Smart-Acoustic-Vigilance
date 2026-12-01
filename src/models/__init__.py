"""Machine learning models, dataset, evaluation, and XAI package."""

from src.models.classifiers import ScreamClassifierFactory
from src.models.dataset import (
    AudioSample,
    dataset_to_arrays,
    generate_synthetic_dataset,
    load_wav_dataset,
)
from src.models.evaluator import (
    PAPER_TABLE_II_METRICS,
    EvaluationReport,
    evaluate_classifier,
)
from src.models.predictor import PredictionResult, ScreamPredictor
from src.models.trainer import ModelTrainer, TrainingBundle
from src.models.xai import compute_global_feature_importance, explain_single_prediction

__all__ = [
    "AudioSample",
    "EvaluationReport",
    "ModelTrainer",
    "PAPER_TABLE_II_METRICS",
    "PredictionResult",
    "ScreamClassifierFactory",
    "ScreamPredictor",
    "TrainingBundle",
    "compute_global_feature_importance",
    "dataset_to_arrays",
    "evaluate_classifier",
    "explain_single_prediction",
    "generate_synthetic_dataset",
    "load_wav_dataset",
]
