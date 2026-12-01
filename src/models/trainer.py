"""Model training, multi-model benchmarking, and artifact persistence."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from src.models.classifiers import ScreamClassifierFactory
from src.models.dataset import AudioSample, dataset_to_arrays, generate_synthetic_dataset
from src.models.evaluator import EvaluationReport, evaluate_classifier
from src.models.xai import compute_global_feature_importance


@dataclass
class TrainingBundle:
    """Results of training and benchmarking all candidate scream classifiers."""

    reports: Dict[str, EvaluationReport]
    models: Dict[str, Any]
    best_model_name: str
    feature_names: List[str]
    xai_importances: List[Tuple[str, float]] = field(default_factory=list)
    X_test: Optional[np.ndarray] = None
    y_test: Optional[np.ndarray] = None


class ModelTrainer:
    """Trains, evaluates, and saves SVM, MLP, RF, KNN, and Hybrid CNN-SVM models."""

    def __init__(
        self,
        preprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        extract_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
        random_state: int = 42,
    ) -> None:
        self.preprocess_fn = preprocess_fn or (lambda x: x.astype(np.float32))
        self.extract_fn = extract_fn
        self.feature_names = feature_names or []
        self.random_state = random_state

    def _featurize(self, waveforms: List[np.ndarray]) -> np.ndarray:
        if self.extract_fn is None:
            raise ValueError("extract_fn must be provided to featurize waveforms.")
        vectors = [self.extract_fn(self.preprocess_fn(wf)) for wf in waveforms]
        return np.vstack(vectors).astype(np.float32)

    def train_and_evaluate(
        self,
        samples: Optional[List[AudioSample]] = None,
        model_names: Tuple[str, ...] = ("svm", "mlp", "rf", "knn", "hybrid_cnn_svm"),
        test_size: float = 0.2,
        save_dir: Optional[Path] = None,
    ) -> TrainingBundle:
        """Train all specified models, evaluate on holdout set, and persist artifacts."""
        if samples is None:
            samples = generate_synthetic_dataset(n_screams=120, n_non_screams=120, seed=self.random_state)

        waveforms, y = dataset_to_arrays(samples)
        X = self._featurize(waveforms)

        if not self.feature_names:
            self.feature_names = [f"feat_{i}" for i in range(X.shape[1])]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

        reports: Dict[str, EvaluationReport] = {}
        models: Dict[str, Any] = {}

        for name in model_names:
            clf = ScreamClassifierFactory.create(name, random_state=self.random_state)
            clf.fit(X_train, y_train)
            report = evaluate_classifier(clf, X_test, y_test, model_name=name)
            models[name] = clf
            reports[name] = report

        best_name = max(reports, key=lambda k: reports[k].f1_score)
        xai_imp = compute_global_feature_importance(
            models[best_name], X_test, y_test, self.feature_names, random_state=self.random_state
        )

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            for name, clf in models.items():
                joblib.dump(clf, save_dir / f"{name}_model.joblib")
            joblib.dump(models[best_name], save_dir / "best_model.joblib")
            summary = {
                "best_model": best_name,
                "metrics": {k: v.to_summary_dict() for k, v in reports.items()},
                "xai_top_features": xai_imp,
            }
            (save_dir / "evaluation_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )

        return TrainingBundle(
            reports=reports,
            models=models,
            best_model_name=best_name,
            feature_names=self.feature_names,
            xai_importances=xai_imp,
            X_test=X_test,
            y_test=y_test,
        )
