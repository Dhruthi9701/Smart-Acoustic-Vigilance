"""Spectral centroid, roll-off, bandwidth, and zero-crossing rate features."""

import numpy as np

from src.features.spectrogram import compute_stft_magnitude


def compute_spectral_centroid(
    audio: np.ndarray, sample_rate: int = 22050, n_fft: int = 2048, hop_length: int = 512
) -> np.ndarray:
    """Compute frame-wise spectral center of mass in Hz."""
    freqs, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    mag_sum = np.sum(mag, axis=0) + 1e-10
    centroid = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    return centroid.astype(np.float32)


def compute_spectral_rolloff(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    roll_percent: float = 0.85,
) -> np.ndarray:
    """Compute frequency below which roll_percent of spectral energy is concentrated."""
    freqs, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    energy = mag ** 2
    cumsum = np.cumsum(energy, axis=0)
    threshold = roll_percent * (cumsum[-1, :] + 1e-10)
    rolloff_idx = np.argmax(cumsum >= threshold[None, :], axis=0)
    return freqs[rolloff_idx].astype(np.float32)


def compute_spectral_bandwidth(
    audio: np.ndarray, sample_rate: int = 22050, n_fft: int = 2048, hop_length: int = 512
) -> np.ndarray:
    """Compute p=2 spectral bandwidth around the spectral centroid."""
    freqs, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    mag_sum = np.sum(mag, axis=0) + 1e-10
    centroid = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    spread = np.sqrt(np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * mag, axis=0) / mag_sum)
    return spread.astype(np.float32)


def compute_zero_crossing_rate(
    audio: np.ndarray, frame_length: int = 2048, hop_length: int = 512
) -> np.ndarray:
    """Compute frame-wise zero-crossing rate."""
    if len(audio) < frame_length:
        crossings = np.sum(np.abs(np.diff(np.signbit(audio))))
        return np.array([crossings / max(1, len(audio) - 1)], dtype=np.float32)

    n_frames = 1 + (len(audio) - frame_length) // hop_length
    zcr = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        frame = audio[i * hop_length : i * hop_length + frame_length]
        zcr[i] = np.mean(np.abs(np.diff(np.signbit(frame))))
    return zcr
