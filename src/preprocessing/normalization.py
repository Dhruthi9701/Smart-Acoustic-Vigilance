"""Amplitude normalization utilities for standardizing audio levels."""

import numpy as np


def peak_normalize(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Scale signal so maximum absolute amplitude equals target_peak."""
    if len(audio) == 0:
        return audio.astype(np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        return audio.astype(np.float32)
    return (audio * (target_peak / peak)).astype(np.float32)


def rms_normalize(audio: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Scale signal to a target root-mean-square energy level."""
    if len(audio) == 0:
        return audio.astype(np.float32)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return audio.astype(np.float32)
    scaled = audio * (target_rms / rms)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)
