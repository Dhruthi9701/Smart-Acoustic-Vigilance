"""Unit tests for acoustic feature extraction."""

import numpy as np

from src.features import (
    AcousticFeatureExtractor,
    compute_chroma,
    compute_mel_spectrogram,
    compute_mfcc,
    compute_spectral_centroid,
    compute_spectral_rolloff,
    compute_wavelet_features,
)


def _sample_signal(sr: int = 22050, duration: float = 2.0) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (0.6 * np.sin(2 * np.pi * 1500 * t) + 0.2 * np.sin(2 * np.pi * 3000 * t)).astype(
        np.float32
    )


def test_mfcc_and_mel_spectrogram_shapes():
    sig = _sample_signal()
    mel = compute_mel_spectrogram(sig, n_mels=64)
    mfcc = compute_mfcc(sig, n_mfcc=20, n_mels=64)
    assert mel.shape[0] == 64
    assert mfcc.shape[0] == 20
    assert mel.shape[1] == mfcc.shape[1]


def test_spectral_centroid_and_rolloff_reflect_high_pitch():
    sig = _sample_signal()
    centroid = compute_spectral_centroid(sig)
    rolloff = compute_spectral_rolloff(sig)
    assert 1800.0 < np.mean(centroid) < 1950.0
    assert 1450.0 < np.mean(rolloff) < 1600.0


def test_chroma_and_wavelet_outputs():
    sig = _sample_signal()
    chroma = compute_chroma(sig, n_chroma=12)
    dwt = compute_wavelet_features(sig, levels=4)
    assert chroma.shape[0] == 12
    assert len(dwt) == 15
    assert np.all(np.isfinite(dwt))


def test_extractor_vector_matches_feature_names():
    sig = _sample_signal()
    extractor = AcousticFeatureExtractor()
    vec, names = extractor.extract_with_names(sig)
    assert len(vec) == len(names)
    assert vec.ndim == 1
    assert np.all(np.isfinite(vec))
