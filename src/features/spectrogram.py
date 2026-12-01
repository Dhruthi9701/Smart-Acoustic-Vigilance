"""STFT and Mel-spectrogram computation using SciPy and NumPy."""

from typing import Tuple
import numpy as np
from scipy.signal import stft


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """Convert frequency in Hz to Mel scale."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """Convert Mel scale back to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int = 22050,
    n_fft: int = 2048,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Construct a triangular Mel filterbank matrix of shape (n_mels, 1 + n_fft // 2)."""
    fmax = min(fmax, sample_rate / 2.0)
    mel_points = np.linspace(hz_to_mel(np.array([fmin]))[0], hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    n_freqs = 1 + n_fft // 2
    fbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, min(center, n_freqs)):
                fbank[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(max(0, center), min(right, n_freqs)):
                fbank[m - 1, k] = (right - k) / (right - center)
    return fbank


def compute_stft_magnitude(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT magnitude matrix (freqs x frames) along with freqs and times."""
    freqs, times, zxx = stft(
        audio.astype(np.float32),
        fs=sample_rate,
        nperseg=n_fft,
        noverlap=max(0, n_fft - hop_length),
    )
    return freqs, times, np.abs(zxx).astype(np.float32)


def compute_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Compute log-scaled Mel-spectrogram in decibels."""
    _, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    power = mag ** 2
    fb = mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    mel_spec = np.dot(fb, power)
    return (10.0 * np.log10(np.maximum(mel_spec, 1e-10))).astype(np.float32)
