"""Model evaluation metrics, confusion matrix, ROC/PR curves, and Paper Table II baseline."""

from dataclasses import dataclass
from typing import Any, Dict, List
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

# Reference performance metrics reported in Table II of the IEEE paper
PAPER_TABLE_II_METRICS: Dict[str, float] = {
    "accuracy": 86.5,
    "precision": 80.2,
    "recall": 88.7,
    "f1_score": 89.4,
    "false_positive_rate": 5.6,
}


@dataclass
class EvaluationReport:
    """Structured evaluation metrics for a trained scream classifier."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    roc_auc: float
    confusion_matrix: List[List[int]]
    fpr_curve: List[float]
    tpr_curve: List[float]
    pr_precision: List[float]
    pr_recall: List[float]

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return scalar metrics dictionary."""
        return {
            "model_name": self.model_name,
            "accuracy": round(self.accuracy * 100.0, 2),
            "precision": round(self.precision * 100.0, 2),
            "recall": round(self.recall * 100.0, 2),
            "f1_score": round(self.f1_score * 100.0, 2),
            "false_positive_rate": round(self.false_positive_rate * 100.0, 2),
            "roc_auc": round(self.roc_auc, 4),
        }


def evaluate_classifier(
    model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str
) -> EvaluationReport:
    """Evaluate a fitted classifier on test features and labels."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr_scalar = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)

    return EvaluationReport(
        model_name=model_name,
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision=float(precision_score(y_test, y_pred, zero_division=0)),
        recall=float(recall_score(y_test, y_pred, zero_division=0)),
        f1_score=float(f1_score(y_test, y_pred, zero_division=0)),
        false_positive_rate=fpr_scalar,
        roc_auc=float(auc(fpr_arr, tpr_arr)),
        confusion_matrix=cm.tolist(),
        fpr_curve=fpr_arr.tolist(),
        tpr_curve=tpr_arr.tolist(),
        pr_precision=pr_prec.tolist(),
        pr_recall=pr_rec.tolist(),
    )
