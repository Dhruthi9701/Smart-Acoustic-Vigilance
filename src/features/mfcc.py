"""Mel-Frequency Cepstral Coefficients (MFCC) and delta feature computation."""

import numpy as np
from scipy.fftpack import dct

from src.features.spectrogram import compute_mel_spectrogram


def compute_mfcc(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_mfcc: int = 20,
    n_mels: int = 64,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute MFCC matrix of shape (n_mfcc, n_frames) via DCT-II of log-mel power."""
    mel_db = compute_mel_spectrogram(
        audio,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    mfcc = dct(mel_db, type=2, axis=0, norm="ortho")[:n_mfcc, :]
    return mfcc.astype(np.float32)


def compute_delta(features: np.ndarray, width: int = 3) -> np.ndarray:
    """Compute finite-difference temporal delta features along the frame axis."""
    if features.shape[1] < 2:
        return np.zeros_like(features)
    padded = np.pad(features, ((0, 0), (width, width)), mode="edge")
    denom = 2.0 * sum(n ** 2 for n in range(1, width + 1))
    delta = np.zeros_like(features, dtype=np.float32)
    for n in range(1, width + 1):
        delta += n * (padded[:, width + n : width + n + features.shape[1]] - padded[:, width - n : width - n + features.shape[1]])
    return (delta / denom).astype(np.float32)
