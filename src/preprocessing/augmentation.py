"""Audio data augmentation techniques for expanding scream/non-scream training sets."""

from typing import List
import numpy as np
from scipy.signal import resample


def add_gaussian_noise(audio: np.ndarray, snr_db: float = 15.0, seed: int = 42) -> np.ndarray:
    """Inject additive white Gaussian noise at a target Signal-to-Noise Ratio (dB)."""
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(audio.astype(np.float64) ** 2) + 1e-12)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=len(audio))
    return np.clip(audio + noise, -1.0, 1.0).astype(np.float32)


def time_shift(audio: np.ndarray, shift_ratio: float = 0.15) -> np.ndarray:
    """Circularly shift audio waveform in time."""
    shift = int(len(audio) * shift_ratio)
    return np.roll(audio, shift).astype(np.float32)


def gain_scale(audio: np.ndarray, factor: float = 0.8) -> np.ndarray:
    """Scale signal amplitude to simulate distance/volume variations."""
    return np.clip(audio * factor, -1.0, 1.0).astype(np.float32)


def time_stretch_simple(audio: np.ndarray, rate: float = 1.1) -> np.ndarray:
    """Resample-based speed/duration perturbation preserving original array length."""
    if len(audio) < 4 or rate <= 0:
        return audio.astype(np.float32)
    stretched_len = max(4, int(round(len(audio) / rate)))
    stretched = resample(audio, stretched_len)
    if len(stretched) >= len(audio):
        return stretched[: len(audio)].astype(np.float32)
    return np.pad(stretched, (0, len(audio) - len(stretched))).astype(np.float32)


def augment_waveform(audio: np.ndarray, seed: int = 42) -> List[np.ndarray]:
    """Generate a deterministic set of augmented variants for a given waveform."""
    return [
        add_gaussian_noise(audio, snr_db=20.0, seed=seed),
        add_gaussian_noise(audio, snr_db=10.0, seed=seed + 1),
        time_shift(audio, shift_ratio=0.12),
        gain_scale(audio, factor=0.75),
        time_stretch_simple(audio, rate=1.08),
    ]
