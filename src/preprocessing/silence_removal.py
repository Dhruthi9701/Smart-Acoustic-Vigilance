"""Energy-based silence removal and active segment extraction."""

from typing import List, Tuple
import numpy as np


def compute_frame_rms_db(
    audio: np.ndarray, frame_length: int = 2048, hop_length: int = 512
) -> np.ndarray:
    """Compute short-time frame RMS energy in decibels relative to peak."""
    if len(audio) < frame_length:
        rms = np.sqrt(np.mean(audio ** 2) + 1e-12)
        return np.array([20.0 * np.log10(rms + 1e-12)], dtype=np.float32)

    num_frames = 1 + (len(audio) - frame_length) // hop_length
    db_values = np.empty(num_frames, dtype=np.float32)
    for i in range(num_frames):
        start = i * hop_length
        frame = audio[start : start + frame_length]
        rms = np.sqrt(np.mean(frame ** 2) + 1e-12)
        db_values[i] = 20.0 * np.log10(rms + 1e-12)
    return db_values


def remove_silence(
    audio: np.ndarray,
    top_db: float = 25.0,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Trim leading, trailing, and internal silent frames below peak - top_db."""
    if len(audio) == 0:
        return audio.astype(np.float32)

    db_frames = compute_frame_rms_db(audio, frame_length=frame_length, hop_length=hop_length)
    peak_db = float(np.max(db_frames))
    threshold_db = peak_db - top_db
    active_frames = np.where(db_frames >= threshold_db)[0]

    if len(active_frames) == 0:
        return audio.astype(np.float32)

    start_sample = int(active_frames[0] * hop_length)
    end_sample = min(len(audio), int(active_frames[-1] * hop_length + frame_length))
    return audio[start_sample:end_sample].astype(np.float32)


def split_active_segments(
    audio: np.ndarray,
    top_db: float = 25.0,
    frame_length: int = 2048,
    hop_length: int = 512,
    min_segment_samples: int = 4410,
) -> List[Tuple[int, int]]:
    """Return (start, end) sample intervals of non-silent audio regions."""
    if len(audio) == 0:
        return []
    db_frames = compute_frame_rms_db(audio, frame_length=frame_length, hop_length=hop_length)
    threshold_db = float(np.max(db_frames)) - top_db
    active = db_frames >= threshold_db

    segments: List[Tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for idx, flag in enumerate(active):
        if flag and not in_seg:
            seg_start = idx * hop_length
            in_seg = True
        elif not flag and in_seg:
            seg_end = min(len(audio), idx * hop_length + frame_length)
            if seg_end - seg_start >= min_segment_samples:
                segments.append((seg_start, seg_end))
            in_seg = False
    if in_seg:
        seg_end = len(audio)
        if seg_end - seg_start >= min_segment_samples:
            segments.append((seg_start, seg_end))
    return segments
