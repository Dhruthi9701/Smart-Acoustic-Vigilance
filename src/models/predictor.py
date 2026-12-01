"""Real-time and batch scream prediction using trained ML models."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
import joblib
import numpy as np

from src.models.xai import explain_single_prediction


@dataclass
class PredictionResult:
    """Structured inference output for an audio segment."""

    label: str
    is_scream: bool
    confidence: float
    model_name: str
    top_reasons: List[Tuple[str, float]] = field(default_factory=list)


class ScreamPredictor:
    """Runs preprocessing, feature extraction, and classification on audio signals."""

    def __init__(
        self,
        model: Any,
        preprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        extract_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
        threshold: float = 0.65,
        model_name: str = "svm",
    ) -> None:
        self.model = model
        self.preprocess_fn = preprocess_fn or (lambda x: x.astype(np.float32))
        self.extract_fn = extract_fn
        self.feature_names = feature_names or []
        self.threshold = threshold
        self.model_name = model_name

    @classmethod
    def from_file(
        cls,
        model_path: Path,
        preprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        extract_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
        threshold: float = 0.65,
        model_name: str = "svm",
    ) -> "ScreamPredictor":
        """Load a persisted joblib model from disk."""
        model = joblib.load(model_path)
        return cls(
            model=model,
            preprocess_fn=preprocess_fn,
            extract_fn=extract_fn,
            feature_names=feature_names,
            threshold=threshold,
            model_name=model_name,
        )

    def predict_waveform(self, audio: np.ndarray) -> PredictionResult:
        """Classify a mono audio waveform as Scream or Non-Scream."""
        if self.extract_fn is None:
            raise ValueError("extract_fn must be set before calling predict_waveform.")

        cleaned = self.preprocess_fn(audio)
        feat_vec = self.extract_fn(cleaned)
        X = feat_vec.reshape(1, -1)

        if hasattr(self.model, "predict_proba"):
            prob_scream = float(self.model.predict_proba(X)[0, 1])
        else:
            pred = int(self.model.predict(X)[0])
            prob_scream = 1.0 if pred == 1 else 0.0

        is_scream = prob_scream >= self.threshold
        label = "Scream" if is_scream else "Non-Scream"

        names = self.feature_names or [f"feat_{i}" for i in range(len(feat_vec))]
        reasons = explain_single_prediction(self.model, feat_vec, names, top_k=5)

        return PredictionResult(
            label=label,
            is_scream=is_scream,
            confidence=prob_scream if is_scream else (1.0 - prob_scream),
            model_name=self.model_name,
            top_reasons=reasons,
        )
