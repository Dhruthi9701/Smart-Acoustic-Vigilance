"""Chroma pitch-class energy feature extraction."""

import numpy as np

from src.features.spectrogram import compute_stft_magnitude


def compute_chroma(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_chroma: int = 12,
) -> np.ndarray:
    """Project STFT magnitude onto 12 pitch-class chroma bins."""
    freqs, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    chroma = np.zeros((n_chroma, mag.shape[1]), dtype=np.float32)

    valid = freqs > 20.0
    valid_freqs = freqs[valid]
    valid_mag = mag[valid, :]

    midi = 69.0 + 12.0 * np.log2(valid_freqs / 440.0)
    pitch_classes = np.mod(np.round(midi).astype(int), n_chroma)

    for c in range(n_chroma):
        mask = pitch_classes == c
        if np.any(mask):
            chroma[c, :] = np.sum(valid_mag[mask, :], axis=0)

    col_norm = np.max(chroma, axis=0, keepdims=True) + 1e-10
    return (chroma / col_norm).astype(np.float32)
