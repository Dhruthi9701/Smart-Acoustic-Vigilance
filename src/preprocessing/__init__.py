"""Audio preprocessing package implementing Table I stages."""

from src.preprocessing.augmentation import (
    add_gaussian_noise,
    augment_waveform,
    gain_scale,
    time_shift,
    time_stretch_simple,
)
from src.preprocessing.filters import bandpass_filter, pre_emphasis
from src.preprocessing.noise_reduction import spectral_subtraction
from src.preprocessing.normalization import peak_normalize, rms_normalize
from src.preprocessing.pipeline import AudioPreprocessor
from src.preprocessing.silence_removal import (
    compute_frame_rms_db,
    remove_silence,
    split_active_segments,
)

__all__ = [
    "AudioPreprocessor",
    "add_gaussian_noise",
    "augment_waveform",
    "bandpass_filter",
    "compute_frame_rms_db",
    "gain_scale",
    "peak_normalize",
    "pre_emphasis",
    "remove_silence",
    "rms_normalize",
    "spectral_subtraction",
    "split_active_segments",
    "time_shift",
    "time_stretch_simple",
]
