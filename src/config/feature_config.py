"""Acoustic feature extraction configuration."""

from dataclasses import dataclass


@dataclass
class FeatureConfig:
    """Parameters for MFCC, spectral, chroma, wavelet, and STFT extraction."""

    n_mfcc: int = 20
    n_mels: int = 64
    n_fft: int = 2048
    hop_length: int = 512
    rolloff_percent: float = 0.85
    n_chroma: int = 12
    wavelet_family: str = "db4"
    wavelet_level: int = 4
    include_deltas: bool = True
    fmin_hz: float = 50.0
    fmax_hz: float = 8000.0
