"""Model training, multi-model benchmarking, and artifact persistence."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.models.classifiers import ScreamClassifierFactory
from src.models.dataset import AudioSample, dataset_to_arrays, generate_synthetic_dataset
from src.models.evaluator import EvaluationReport, evaluate_classifier
from src.models.xai import compute_global_feature_importance
from src.preprocessing.augmentation import augment_waveform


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

        reports: Dict[str, EvaluationReport] = {}
        models: Dict[str, Any] = {}

        if len(samples) < 120:
            # Small real-world dataset: evaluate via 5-fold Stratified CV with train-fold-only augmentation
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            oof_preds = {name: np.zeros(len(y), dtype=np.int64) for name in model_names}
            oof_probs = {name: np.zeros(len(y), dtype=np.float64) for name in model_names}

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                aug_waves: List[np.ndarray] = []
                aug_labels: List[int] = []
                n_pos = int(np.sum(y[train_idx] == 1))
                n_neg = int(np.sum(y[train_idx] == 0))
                imbalanced = n_pos < int(0.7 * n_neg)
                for idx in train_idx:
                    wf = waveforms[idx]
                    lbl = int(y[idx])
                    aug_waves.append(wf)
                    aug_labels.append(lbl)
                    if not imbalanced or lbl == 1:
                        for aug_wf in augment_waveform(wf, seed=self.random_state + fold_idx * 100 + idx):
                            aug_waves.append(aug_wf)
                            aug_labels.append(lbl)

                X_tr_aug = self._featurize(aug_waves)
                y_tr_aug = np.array(aug_labels, dtype=np.int64)
                X_val = X[val_idx]

                for name in model_names:
                    clf = ScreamClassifierFactory.create(name, random_state=self.random_state)
                    clf.fit(X_tr_aug, y_tr_aug)
                    oof_preds[name][val_idx] = clf.predict(X_val)
                    if hasattr(clf, "predict_proba"):
                        oof_probs[name][val_idx] = clf.predict_proba(X_val)[:, 1]
                    else:
                        oof_probs[name][val_idx] = oof_preds[name][val_idx].astype(float)

            for name in model_names:
                y_pred = oof_preds[name]
                y_prob = oof_probs[name]
                cm = confusion_matrix(y, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()
                fpr_scalar = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
                fpr_arr, tpr_arr, _ = roc_curve(y, y_prob)
                pr_prec, pr_rec, _ = precision_recall_curve(y, y_prob)
                reports[name] = EvaluationReport(
                    model_name=name,
                    accuracy=float(accuracy_score(y, y_pred)),
                    precision=float(precision_score(y, y_pred, zero_division=0)),
                    recall=float(recall_score(y, y_pred, zero_division=0)),
                    f1_score=float(f1_score(y, y_pred, zero_division=0)),
                    false_positive_rate=fpr_scalar,
                    roc_auc=float(auc(fpr_arr, tpr_arr)),
                    confusion_matrix=cm.tolist(),
                    fpr_curve=fpr_arr.tolist(),
                    tpr_curve=tpr_arr.tolist(),
                    pr_precision=pr_prec.tolist(),
                    pr_recall=pr_rec.tolist(),
                )

            # Fit final deployable models on full dataset + augmentation
            full_waves: List[np.ndarray] = []
            full_labels: List[int] = []
            for idx, (wf, lbl) in enumerate(zip(waveforms, y)):
                full_waves.append(wf)
                full_labels.append(int(lbl))
                for aug_wf in augment_waveform(wf, seed=self.random_state + idx):
                    full_waves.append(aug_wf)
                    full_labels.append(int(lbl))
            X_full = self._featurize(full_waves)
            y_full = np.array(full_labels, dtype=np.int64)
            for name in model_names:
                clf = ScreamClassifierFactory.create(name, random_state=self.random_state)
                clf.fit(X_full, y_full)
                models[name] = clf
            X_test, y_test = X, y
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state, stratify=y
            )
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
