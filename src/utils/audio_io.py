"""WAV audio file I/O and signal validation utilities."""

from pathlib import Path
from typing import Tuple
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample


def load_wav(file_path: Path, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    """Load a WAV file as mono float32 normalized to [-1.0, 1.0] and resample if needed."""
    sr, data = wavfile.read(str(file_path))
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)

    if sr != target_sr and len(audio) > 0:
        num_target = int(round(len(audio) * (target_sr / sr)))
        audio = resample(audio, num_target).astype(np.float32)
        sr = target_sr

    return audio, sr


def save_wav(file_path: Path, audio: np.ndarray, sample_rate: int = 22050) -> Path:
    """Save a float32/float64 mono audio signal to a 16-bit PCM WAV file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(file_path), sample_rate, pcm)
    return file_path


def pad_or_truncate(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Ensure audio array has exact length target_length by zero-padding or truncating."""
    if len(audio) == target_length:
        return audio
    if len(audio) > target_length:
        return audio[:target_length]
    pad_width = target_length - len(audio)
    return np.pad(audio, (0, pad_width), mode="constant")
