"""Bandpass and pre-emphasis digital filters for acoustic preprocessing."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_filter(
    audio: np.ndarray,
    sample_rate: int = 22050,
    low_hz: float = 300.0,
    high_hz: float = 4000.0,
    order: int = 5,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to isolate vocal/scream frequencies."""
    if len(audio) < 12:
        return audio.astype(np.float32)

    nyquist = 0.5 * sample_rate
    low = max(1e-4, low_hz / nyquist)
    high = min(0.999, high_hz / nyquist)
    if low >= high:
        return audio.astype(np.float32)

    sos = butter(order, [low, high], btype="band", output="sos")
    filtered = sosfiltfilt(sos, audio.astype(np.float64))
    return filtered.astype(np.float32)


def pre_emphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """Boost high-frequency energy using a first-order pre-emphasis filter."""
    if len(audio) < 2:
        return audio.astype(np.float32)
    emphasized = np.append(audio[0], audio[1:] - coeff * audio[:-1])
    return emphasized.astype(np.float32)
