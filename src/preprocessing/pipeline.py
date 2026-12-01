"""End-to-end audio preprocessing pipeline matching Table I of the paper."""

from dataclasses import dataclass
from typing import Dict
import numpy as np

from src.preprocessing.filters import bandpass_filter, pre_emphasis
from src.preprocessing.noise_reduction import spectral_subtraction
from src.preprocessing.normalization import peak_normalize
from src.preprocessing.silence_removal import remove_silence


@dataclass
class AudioPreprocessor:
    """Applies bandpass filtering, noise reduction, normalization, and silence removal."""

    sample_rate: int = 22050
    target_duration_sec: float = 3.0
    low_hz: float = 300.0
    high_hz: float = 4000.0
    bandpass_order: int = 5
    silence_top_db: float = 25.0
    target_peak: float = 0.95
    use_spectral_subtraction: bool = True
    use_pre_emphasis: bool = False

    def _fit_length(self, audio: np.ndarray) -> np.ndarray:
        target_len = int(self.sample_rate * self.target_duration_sec)
        if len(audio) == target_len:
            return audio
        if len(audio) > target_len:
            # Select the target_len window with highest RMS energy so the scream isn't truncated
            step = max(1, target_len // 8)
            best_start = 0
            best_energy = -1.0
            for start in range(0, len(audio) - target_len + 1, step):
                win = audio[start : start + target_len]
                energy = float(np.mean(win ** 2))
                if energy > best_energy:
                    best_energy = energy
                    best_start = start
            return audio[best_start : best_start + target_len]
        return np.pad(audio, (0, target_len - len(audio)), mode="constant").astype(np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Run the full preprocessing chain and return fixed-length float32 audio."""
        sig = audio.astype(np.float32)
        if self.use_pre_emphasis:
            sig = pre_emphasis(sig)

        sig = bandpass_filter(
            sig,
            sample_rate=self.sample_rate,
            low_hz=self.low_hz,
            high_hz=self.high_hz,
            order=self.bandpass_order,
        )

        if self.use_spectral_subtraction:
            sig = spectral_subtraction(sig, sample_rate=self.sample_rate)

        sig = peak_normalize(sig, target_peak=self.target_peak)
        sig = remove_silence(sig, top_db=self.silence_top_db)
        sig = peak_normalize(sig, target_peak=self.target_peak)
        return self._fit_length(sig)

    def process_with_stages(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """Return intermediate signals at each preprocessing stage for visualization."""
        raw = audio.astype(np.float32)
        filtered = bandpass_filter(
            raw,
            sample_rate=self.sample_rate,
            low_hz=self.low_hz,
            high_hz=self.high_hz,
            order=self.bandpass_order,
        )
        denoised = (
            spectral_subtraction(filtered, sample_rate=self.sample_rate)
            if self.use_spectral_subtraction
            else filtered
        )
        normalized = peak_normalize(denoised, target_peak=self.target_peak)
        trimmed = remove_silence(normalized, top_db=self.silence_top_db)
        final = self._fit_length(peak_normalize(trimmed, target_peak=self.target_peak))
        return {
            "raw": raw,
            "bandpass": filtered,
            "denoised": denoised,
            "normalized": normalized,
            "silence_removed": trimmed,
            "final": final,
        }
