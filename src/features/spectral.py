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


def compute_spectral_flatness(
    audio: np.ndarray, sample_rate: int = 22050, n_fft: int = 2048, hop_length: int = 512
) -> np.ndarray:
    """Compute Wiener entropy (spectral flatness): geometric mean / arithmetic mean of power."""
    _, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    power = mag ** 2 + 1e-10
    geo_mean = np.exp(np.mean(np.log(power), axis=0))
    arith_mean = np.mean(power, axis=0)
    return (geo_mean / (arith_mean + 1e-10)).astype(np.float32)


def compute_spectral_flux(
    audio: np.ndarray, sample_rate: int = 22050, n_fft: int = 2048, hop_length: int = 512
) -> np.ndarray:
    """Compute frame-to-frame L2 spectral flux capturing abrupt scream onsets."""
    _, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    norm_mag = mag / (np.sum(mag, axis=0, keepdims=True) + 1e-10)
    diff = np.diff(norm_mag, axis=1, prepend=norm_mag[:, :1])
    flux = np.sqrt(np.sum(diff ** 2, axis=0))
    return flux.astype(np.float32)


def compute_onset_strength(
    audio: np.ndarray, sample_rate: int = 22050, n_fft: int = 2048, hop_length: int = 512
) -> np.ndarray:
    """Compute half-wave rectified positive spectral difference (onset novelty)."""
    _, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    log_mag = np.log1p(mag)
    pos_diff = np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1]))
    return np.mean(pos_diff, axis=0).astype(np.float32)


def compute_spectral_contrast(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_bands: int = 6,
) -> np.ndarray:
    """Compute sub-band spectral peak-to-valley contrast (dB) across octave bands."""
    freqs, _, mag = compute_stft_magnitude(audio, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length)
    edges = np.geomspace(100.0, min(8000.0, sample_rate / 2.0), n_bands + 1)
    contrast = np.zeros((n_bands, mag.shape[1]), dtype=np.float32)
    for b in range(n_bands):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(mask):
            continue
        band = mag[mask, :] + 1e-10
        peak = np.percentile(band, 90, axis=0)
        valley = np.percentile(band, 10, axis=0)
        contrast[b, :] = 20.0 * np.log10(peak / (valley + 1e-10))
    return contrast


def compute_pitch_f0(
    audio: np.ndarray,
    sample_rate: int = 22050,
    frame_length: int = 2048,
    hop_length: int = 512,
    fmin: float = 80.0,
    fmax: float = 3000.0,
) -> np.ndarray:
    """Estimate frame-wise fundamental frequency F0 (Hz) via normalized autocorrelation."""
    if len(audio) < frame_length:
        return np.array([0.0], dtype=np.float32)
    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(frame_length // 2, int(sample_rate / fmin))
    n_frames = 1 + (len(audio) - frame_length) // hop_length
    f0 = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        frame = audio[i * hop_length : i * hop_length + frame_length]
        frame = frame - np.mean(frame)
        energy = float(np.sum(frame ** 2))
        if energy < 1e-6:
            continue
        ac = np.correlate(frame, frame, mode="full")[frame_length - 1 :]
        if max_lag > min_lag:
            seg = ac[min_lag:max_lag]
            best_lag = int(np.argmax(seg)) + min_lag
            if ac[best_lag] > 0.25 * energy:
                f0[i] = float(sample_rate / best_lag)
    return f0
