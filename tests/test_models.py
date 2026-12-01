"""Unit tests for dataset generation, classifiers, trainer, and XAI."""

import numpy as np

from src.models import (
    ModelTrainer,
    ScreamPredictor,
    generate_synthetic_dataset,
)


def _quick_features(audio: np.ndarray) -> np.ndarray:
    """Lightweight spectral/time feature helper for standalone model unit tests."""
    fft_mag = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / 22050)
    centroid = float(np.sum(freqs * fft_mag) / (np.sum(fft_mag) + 1e-8))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(audio)))))
    high_energy = float(np.sum(fft_mag[freqs > 800.0] ** 2) / (np.sum(fft_mag ** 2) + 1e-8))
    return np.array([centroid, rms, peak, zcr, high_energy], dtype=np.float32)


def test_synthetic_dataset_is_balanced():
    samples = generate_synthetic_dataset(n_screams=20, n_non_screams=20, seed=7)
    assert len(samples) == 40
    assert sum(s.label for s in samples) == 20


def test_trainer_trains_svm_and_mlp_and_predicts(tmp_path):
    samples = generate_synthetic_dataset(n_screams=30, n_non_screams=30, seed=42)
    names = ["centroid", "rms", "peak", "zcr", "high_energy"]
    trainer = ModelTrainer(extract_fn=_quick_features, feature_names=names, random_state=42)
    bundle = trainer.train_and_evaluate(
        samples=samples,
        model_names=("svm", "mlp", "rf", "knn"),
        save_dir=tmp_path,
    )
    assert bundle.reports["svm"].accuracy >= 0.85
    assert bundle.reports["mlp"].accuracy >= 0.85
    assert (tmp_path / "best_model.joblib").exists()
    assert (tmp_path / "evaluation_summary.json").exists()

    predictor = ScreamPredictor.from_file(
        tmp_path / "svm_model.joblib",
        extract_fn=_quick_features,
        feature_names=names,
        threshold=0.5,
    )
    scream_sample = next(s for s in samples if s.label == 1)
    res = predictor.predict_waveform(scream_sample.waveform)
    assert res.label in ("Scream", "Non-Scream")
    assert len(res.top_reasons) == 5
