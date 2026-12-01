"""Unified AcousticFeatureExtractor combining MFCC, spectral, chroma, and wavelet features."""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from src.features.chroma import compute_chroma
from src.features.mfcc import compute_delta, compute_mfcc
from src.features.spectral import (
    compute_onset_strength,
    compute_pitch_f0,
    compute_spectral_bandwidth,
    compute_spectral_centroid,
    compute_spectral_contrast,
    compute_spectral_flatness,
    compute_spectral_flux,
    compute_spectral_rolloff,
    compute_zero_crossing_rate,
)
from src.features.wavelet import compute_wavelet_features


@dataclass
class AcousticFeatureExtractor:
    """Extracts a fixed-length, named feature vector from a preprocessed audio signal."""

    sample_rate: int = 22050
    n_mfcc: int = 20
    n_mels: int = 64
    n_fft: int = 2048
    hop_length: int = 512
    rolloff_percent: float = 0.85
    n_chroma: int = 12
    wavelet_level: int = 4
    include_deltas: bool = True

    def get_feature_names(self) -> List[str]:
        """Return human-readable names matching each element of the extracted vector."""
        names: List[str] = []
        for i in range(self.n_mfcc):
            names.extend([f"mfcc_{i}_mean", f"mfcc_{i}_std"])
        if self.include_deltas:
            for i in range(self.n_mfcc):
                names.extend([f"mfcc_delta_{i}_mean", f"mfcc_delta_{i}_std"])

        for stat in ("mean", "std", "max"):
            names.append(f"spectral_centroid_{stat}")
        for stat in ("mean", "std"):
            names.append(f"spectral_rolloff_{stat}")
            names.append(f"spectral_bandwidth_{stat}")
            names.append(f"zcr_{stat}")
            names.append(f"spectral_flatness_{stat}")
            names.append(f"spectral_flux_{stat}")
            names.append(f"onset_strength_{stat}")
            names.append(f"pitch_f0_{stat}")
        names.extend(["spectral_flux_max", "onset_strength_max", "pitch_f0_max"])

        for b in range(6):
            names.extend([f"spectral_contrast_{b}_mean", f"spectral_contrast_{b}_std"])

        for c in range(self.n_chroma):
            names.extend([f"chroma_{c}_mean", f"chroma_{c}_std"])

        for lvl in range(self.wavelet_level + 1):
            names.extend([f"dwt_band_{lvl}_rel_energy", f"dwt_band_{lvl}_std", f"dwt_band_{lvl}_abs_mean"])
        return names

    def extract(self, audio: np.ndarray) -> np.ndarray:
        """Extract 1D float32 feature vector from mono audio."""
        sig = audio.astype(np.float32)
        parts: List[np.ndarray] = []

        mfcc = compute_mfcc(
            sig,
            sample_rate=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        mfcc_stats = np.column_stack([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]).ravel()
        parts.append(mfcc_stats)

        if self.include_deltas:
            delta = compute_delta(mfcc)
            delta_stats = np.column_stack([np.mean(delta, axis=1), np.std(delta, axis=1)]).ravel()
            parts.append(delta_stats)

        centroid = compute_spectral_centroid(sig, self.sample_rate, self.n_fft, self.hop_length)
        rolloff = compute_spectral_rolloff(
            sig, self.sample_rate, self.n_fft, self.hop_length, self.rolloff_percent
        )
        bandwidth = compute_spectral_bandwidth(sig, self.sample_rate, self.n_fft, self.hop_length)
        zcr = compute_zero_crossing_rate(sig, self.n_fft, self.hop_length)
        flatness = compute_spectral_flatness(sig, self.sample_rate, self.n_fft, self.hop_length)
        flux = compute_spectral_flux(sig, self.sample_rate, self.n_fft, self.hop_length)
        onset = compute_onset_strength(sig, self.sample_rate, self.n_fft, self.hop_length)
        f0 = compute_pitch_f0(sig, self.sample_rate, self.n_fft, self.hop_length)

        parts.append(
            np.array(
                [
                    np.mean(centroid),
                    np.std(centroid),
                    np.max(centroid),
                    np.mean(rolloff),
                    np.std(rolloff),
                    np.mean(bandwidth),
                    np.std(bandwidth),
                    np.mean(zcr),
                    np.std(zcr),
                    np.mean(flatness),
                    np.std(flatness),
                    np.mean(flux),
                    np.std(flux),
                    np.mean(onset),
                    np.std(onset),
                    np.mean(f0),
                    np.std(f0),
                    np.max(flux),
                    np.max(onset),
                    np.max(f0),
                ],
                dtype=np.float32,
            )
        )

        contrast = compute_spectral_contrast(sig, self.sample_rate, self.n_fft, self.hop_length, n_bands=6)
        contrast_stats = np.column_stack([np.mean(contrast, axis=1), np.std(contrast, axis=1)]).ravel()
        parts.append(contrast_stats)

        chroma = compute_chroma(sig, self.sample_rate, self.n_fft, self.hop_length, self.n_chroma)
        chroma_stats = np.column_stack([np.mean(chroma, axis=1), np.std(chroma, axis=1)]).ravel()
        parts.append(chroma_stats)

        dwt_feats = compute_wavelet_features(sig, levels=self.wavelet_level)
        parts.append(dwt_feats)

        vector = np.concatenate(parts).astype(np.float32)
        return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_with_names(self, audio: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Return both the feature vector and its matching feature names."""
        return self.extract(audio), self.get_feature_names()
