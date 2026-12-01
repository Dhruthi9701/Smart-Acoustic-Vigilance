"""Synthetic and real WAV acoustic dataset loader for scream vs non-scream."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample


@dataclass
class AudioSample:
    """Container for a single labeled audio waveform."""

    waveform: np.ndarray
    label: int  # 1 = scream, 0 = non-scream
    category: str
    sample_rate: int = 22050


def _synthesize_scream(rng: np.random.Generator, sr: int = 22050, duration: float = 3.0) -> np.ndarray:
    """Synthesize a distress scream across male/female/child pitch ranges with realistic noise masking."""
    n = int(sr * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    # Realistic scream F0: male (~450-950 Hz) to female/child (~950-2400 Hz)
    f0 = rng.uniform(480.0, 2300.0)
    vibrato = rng.uniform(10.0, 35.0) * np.sin(2 * np.pi * rng.uniform(4.0, 12.0) * t)
    inst_freq = f0 + vibrato + rng.uniform(-180.0, 180.0) * t
    phase = 2 * np.pi * np.cumsum(inst_freq) / sr

    sig = (
        0.52 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase + rng.uniform(0.0, 1.0))
        + 0.16 * np.sin(3.0 * phase + rng.uniform(0.0, 1.5))
    )

    # Abrupt onset burst envelope (some distant/short screams, some sustained)
    onset_idx = int(rng.uniform(0.05, 0.45) * n)
    burst_len = int(rng.uniform(0.22, 0.80) * n)
    env = np.zeros(n, dtype=np.float32)
    end_idx = min(n, onset_idx + burst_len)
    ramp = min(int(0.025 * sr), end_idx - onset_idx)
    if ramp > 0:
        env[onset_idx : onset_idx + ramp] = np.linspace(0.0, 1.0, ramp)
        env[onset_idx + ramp : end_idx] = rng.uniform(0.45, 1.0)

    # Realistic vocal harshness + heavy environmental masking (traffic, crowd, distant mic)
    scream_gain = rng.uniform(0.35, 1.0)
    harshness = rng.normal(0.0, 0.14, size=n)
    noise_level = rng.uniform(0.08, 0.45)
    bg_noise = rng.normal(0.0, noise_level, size=n)
    traffic_hum = rng.uniform(0.05, 0.30) * np.sin(2 * np.pi * rng.uniform(80.0, 320.0) * t)
    out = (scream_gain * (sig * env + harshness * env) + bg_noise + traffic_hum).astype(np.float32)
    peak = np.max(np.abs(out)) + 1e-8
    return (0.9 * out / peak).astype(np.float32)


def _synthesize_non_scream(
    rng: np.random.Generator, sr: int = 22050, duration: float = 3.0, kind: str = "speech"
) -> np.ndarray:
    """Synthesize non-scream audio including hard negatives (shouting, sirens, laughter, music, traffic)."""
    n = int(sr * duration)
    t = np.linspace(0, duration, n, endpoint=False)

    if kind == "speech":
        f0 = rng.uniform(120.0, 340.0)
        sig = 0.5 * np.sin(2 * np.pi * f0 * t) + 0.30 * np.sin(2 * np.pi * 2 * f0 * t)
        mod = 0.5 * (1.0 + np.sin(2 * np.pi * rng.uniform(2.5, 6.0) * t))
        out = sig * mod + rng.normal(0.0, rng.uniform(0.04, 0.18), size=n)
    elif kind == "music":
        base = rng.uniform(240.0, 720.0)
        out = (
            0.35 * np.sin(2 * np.pi * base * t)
            + 0.30 * np.sin(2 * np.pi * (base * 1.25) * t)
            + 0.25 * np.sin(2 * np.pi * (base * 1.5) * t)
        )
        out += rng.normal(0.0, rng.uniform(0.04, 0.16), size=n)
    elif kind == "traffic":
        white = rng.normal(0.0, 0.28, size=n)
        out = np.convolve(white, np.ones(9) / 9.0, mode="same")
        # Occasional car horn
        if rng.random() > 0.45:
            horn_t = (t > 0.8) & (t < 1.6)
            out[horn_t] += 0.45 * np.sin(2 * np.pi * rng.uniform(420.0, 880.0) * t[horn_t])
    elif kind == "siren":
        f0 = rng.uniform(650.0, 1550.0)
        sweep = f0 + 300.0 * np.sin(2 * np.pi * rng.uniform(1.0, 2.5) * t)
        phase = 2 * np.pi * np.cumsum(sweep) / sr
        out = 0.55 * np.sin(phase) + rng.normal(0.0, rng.uniform(0.06, 0.20), size=n)
    else:  # shouting / joyful scream / laughter (hard negative!)
        f0 = rng.uniform(420.0, 1250.0)
        pulses = np.maximum(0.0, np.sin(2 * np.pi * rng.uniform(2.5, 5.5) * t))
        sig = 0.5 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
        out = sig * pulses + rng.normal(0.0, rng.uniform(0.06, 0.22), size=n)

    peak = np.max(np.abs(out)) + 1e-8
    return (0.85 * out / peak).astype(np.float32)


def generate_synthetic_dataset(
    n_screams: int = 120,
    n_non_screams: int = 120,
    sample_rate: int = 22050,
    duration_sec: float = 3.0,
    seed: int = 42,
) -> List[AudioSample]:
    """Generate a balanced, reproducible synthetic dataset for training and benchmarking."""
    rng = np.random.default_rng(seed)
    samples: List[AudioSample] = []

    for _ in range(n_screams):
        wf = _synthesize_scream(rng, sr=sample_rate, duration=duration_sec)
        samples.append(AudioSample(waveform=wf, label=1, category="scream", sample_rate=sample_rate))

    non_scream_kinds = ("speech", "music", "traffic", "laughter", "siren")
    for idx in range(n_non_screams):
        kind = non_scream_kinds[idx % len(non_scream_kinds)]
        wf = _synthesize_non_scream(rng, sr=sample_rate, duration=duration_sec, kind=kind)
        samples.append(AudioSample(waveform=wf, label=0, category=kind, sample_rate=sample_rate))

    rng.shuffle(samples)
    return samples


def load_wav_dataset(data_dir: Path, sample_rate: int = 22050) -> List[AudioSample]:
    """Load real WAV files from data_dir/scream and data_dir/non_scream if available."""
    samples: List[AudioSample] = []
    for folder, label in (("scream", 1), ("non_scream", 0)):
        sub = data_dir / folder
        if not sub.exists():
            continue
        for wav_path in sorted(sub.glob("*.wav")):
            sr, data = wavfile.read(str(wav_path))
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if np.issubdtype(data.dtype, np.integer):
                wf = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
            else:
                wf = data.astype(np.float32)
            if sr != sample_rate and len(wf) > 0:
                wf = resample(wf, int(round(len(wf) * sample_rate / sr))).astype(np.float32)
            samples.append(AudioSample(waveform=wf, label=label, category=folder, sample_rate=sample_rate))
    return samples


def dataset_to_arrays(samples: List[AudioSample]) -> Tuple[List[np.ndarray], np.ndarray]:
    """Split AudioSample list into waveforms and integer label array."""
    waveforms = [s.waveform for s in samples]
    labels = np.array([s.label for s in samples], dtype=np.int64)
    return waveforms, labels
