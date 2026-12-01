"""Unit tests for the audio preprocessing pipeline."""

import numpy as np

from src.preprocessing import (
    AudioPreprocessor,
    add_gaussian_noise,
    augment_waveform,
    bandpass_filter,
    peak_normalize,
    remove_silence,
    spectral_subtraction,
)


def _make_sine(freq: float = 1200.0, duration: float = 1.0, sr: int = 22050) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_bandpass_attenuates_out_of_band_frequencies():
    sr = 22050
    low_rumble = _make_sine(freq=60.0, sr=sr)
    scream_band = _make_sine(freq=1500.0, sr=sr)
    filtered_low = bandpass_filter(low_rumble, sample_rate=sr, low_hz=300.0, high_hz=4000.0)
    filtered_mid = bandpass_filter(scream_band, sample_rate=sr, low_hz=300.0, high_hz=4000.0)
    assert np.sqrt(np.mean(filtered_low ** 2)) < 0.05
    assert np.sqrt(np.mean(filtered_mid ** 2)) > 0.25


def test_peak_normalize_reaches_target_peak():
    sig = _make_sine(freq=1000.0) * 0.1
    normed = peak_normalize(sig, target_peak=0.9)
    assert np.isclose(np.max(np.abs(normed)), 0.9, atol=1e-4)


def test_remove_silence_trims_leading_trailing_zeros():
    sr = 22050
    silence = np.zeros(sr // 2, dtype=np.float32)
    tone = _make_sine(freq=1200.0, duration=0.5, sr=sr)
    padded = np.concatenate([silence, tone, silence])
    trimmed = remove_silence(padded, top_db=20.0)
    assert len(trimmed) < len(padded)


def test_spectral_subtraction_and_augmentation():
    sig = _make_sine(freq=1400.0, duration=1.0)
    noisy = add_gaussian_noise(sig, snr_db=10.0)
    cleaned = spectral_subtraction(noisy)
    assert len(cleaned) == len(noisy)
    variants = augment_waveform(sig)
    assert len(variants) == 5


def test_preprocessor_pipeline_fixed_length():
    sig = _make_sine(freq=1600.0, duration=1.5)
    prep = AudioPreprocessor(sample_rate=22050, target_duration_sec=3.0)
    out = prep.process(sig)
    assert len(out) == 22050 * 3
    stages = prep.process_with_stages(sig)
    assert set(stages.keys()) == {
        "raw",
        "bandpass",
        "denoised",
        "normalized",
        "silence_removed",
        "final",
    }
