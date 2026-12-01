"""Audio capture and preprocessing configuration."""

from dataclasses import dataclass


@dataclass
class AudioConfig:
    """Parameters governing audio sampling, filtering, and segmentation."""

    sample_rate: int = 22050
    duration_sec: float = 3.0
    channels: int = 1
    bandpass_low_hz: float = 150.0
    bandpass_high_hz: float = 7500.0
    bandpass_order: int = 5
    silence_threshold_db: float = 40.0
    frame_length: int = 2048
    hop_length: int = 512
    normalize_target_peak: float = 0.95
    enable_spectral_subtraction: bool = False

    @property
    def num_samples(self) -> int:
        """Total expected samples per analysis window."""
        return int(self.sample_rate * self.duration_sec)
