"""Discrete Wavelet Transform (DWT) time-frequency feature extraction."""

from typing import List
import numpy as np


def _haar_dwt_level(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single-level Haar DWT returning (approximation, detail) coefficients."""
    if len(signal) % 2 != 0:
        signal = np.pad(signal, (0, 1), mode="edge")
    even = signal[0::2]
    odd = signal[1::2]
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    approx = (even + odd) * inv_sqrt2
    detail = (even - odd) * inv_sqrt2
    return approx, detail


def compute_wavelet_features(audio: np.ndarray, levels: int = 4) -> np.ndarray:
    """Extract multi-level DWT energy, std, and log-energy entropy across sub-bands."""
    sig = audio.astype(np.float64)
    if len(sig) < 16:
        sig = np.pad(sig, (0, 16 - len(sig)), mode="constant")

    subbands: List[np.ndarray] = []
    approx = sig
    for _ in range(levels):
        if len(approx) < 4:
            break
        approx, detail = _haar_dwt_level(approx)
        subbands.append(detail)
    subbands.append(approx)

    feats: List[float] = []
    total_energy = sum(float(np.sum(sb ** 2)) for sb in subbands) + 1e-12
    for sb in subbands:
        energy = float(np.sum(sb ** 2))
        rel_energy = energy / total_energy
        std_val = float(np.std(sb))
        mean_abs = float(np.mean(np.abs(sb)))
        feats.extend([rel_energy, std_val, mean_abs])

    return np.array(feats, dtype=np.float32)
