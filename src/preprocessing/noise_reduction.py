"""Spectral subtraction and adaptive noise reduction for noisy environments."""

import numpy as np
from scipy.signal import istft, stft


def spectral_subtraction(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    noise_factor: float = 1.2,
    spectral_floor: float = 0.05,
) -> np.ndarray:
    """Suppress stationary background noise via magnitude spectral subtraction."""
    if len(audio) < n_fft:
        return audio.astype(np.float32)

    _, _, zxx = stft(audio, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)
    mag = np.abs(zxx)
    phase = np.angle(zxx)

    # Estimate noise profile from the lowest-energy 20% of time frames
    frame_energy = np.mean(mag ** 2, axis=0)
    k = max(1, int(0.2 * len(frame_energy)))
    quiet_indices = np.argsort(frame_energy)[:k]
    noise_profile = np.mean(mag[:, quiet_indices], axis=1, keepdims=True)

    cleaned_mag = np.maximum(mag - noise_factor * noise_profile, spectral_floor * mag)
    cleaned_zxx = cleaned_mag * np.exp(1j * phase)

    _, reconstructed = istft(
        cleaned_zxx, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length
    )
    if len(reconstructed) >= len(audio):
        return reconstructed[: len(audio)].astype(np.float32)
    return np.pad(reconstructed, (0, len(audio) - len(reconstructed))).astype(np.float32)
