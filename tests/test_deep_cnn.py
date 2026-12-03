"""Unit tests for PyTorch SpectrogramCNNClassifier."""

import numpy as np

from src.models.deep_cnn import SpectrogramCNNClassifier


def test_spectrogram_cnn_fits_and_predicts():
    rng = np.random.default_rng(42)
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    waves = []
    labels = []
    for i in range(6):
        waves.append((0.5 * np.sin(2 * np.pi * 1600 * t) + rng.normal(0, 0.05, sr)).astype(np.float32))
        labels.append(1)
        waves.append((0.5 * np.sin(2 * np.pi * 220 * t) + rng.normal(0, 0.05, sr)).astype(np.float32))
        labels.append(0)

    cnn = SpectrogramCNNClassifier(sample_rate=sr, epochs=3, batch_size=4, random_state=42)
    cnn.fit(waves, np.array(labels))
    probs = cnn.predict_proba(waves[:2])
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert cnn.parameter_count() > 1000
