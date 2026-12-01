"""Acoustic signal, spectrogram/MFCC, XAI importance, and SNR robustness charts."""

from pathlib import Path
from typing import List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_preprocessing_stages(
    raw: np.ndarray,
    bandpass: np.ndarray,
    denoised: np.ndarray,
    sample_rate: int,
    output_path: Path,
) -> Path:
    """Plot Raw vs Bandpass-Filtered vs Spectral-Subtracted waveforms."""
    t = np.arange(len(raw)) / float(sample_rate)
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 6.2), sharex=True, dpi=150)

    for ax, sig, title, color in (
        (axes[0], raw, "1. Raw Acoustic Signal", "#6b7280"),
        (axes[1], bandpass, "2. Butterworth Bandpass Filtered (300 - 4000 Hz)", "#2563eb"),
        (axes[2], denoised, "3. Spectral Subtraction Denoised & Normalized", "#16a34a"),
    ):
        ax.plot(t[: len(sig)], sig, linewidth=0.7, color=color)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("Amplitude")
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[2].set_xlabel("Time (s)")
    plt.suptitle("Audio Preprocessing Pipeline Stages", fontsize=12, fontweight="bold")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_scream_vs_nonscream_spectrogram(
    scream_mel: np.ndarray,
    nonscream_mel: np.ndarray,
    output_path: Path,
) -> Path:
    """Side-by-side Mel-spectrogram comparison of Scream vs Non-Scream audio."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)

    im1 = ax1.imshow(scream_mel, origin="lower", aspect="auto", cmap="magma")
    ax1.set_title("Scream Mel-Spectrogram (dB)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Mel Band")
    fig.colorbar(im1, ax=ax1, fraction=0.046)

    im2 = ax2.imshow(nonscream_mel, origin="lower", aspect="auto", cmap="magma")
    ax2.set_title("Non-Scream Mel-Spectrogram (dB)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Mel Band")
    fig.colorbar(im2, ax=ax2, fraction=0.046)

    plt.suptitle("Time-Frequency Spectrogram Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_xai_feature_importance(
    importances: List[Tuple[str, float]], output_path: Path
) -> Path:
    """Horizontal bar chart of top XAI permutation feature importances."""
    top = importances[:15][::-1]
    names = [item[0] for item in top]
    vals = [item[1] for item in top]

    fig, ax = plt.subplots(figsize=(9.2, 5.5), dpi=150)
    ax.barh(names, vals, color="#7c3aed", edgecolor="#1f2937", linewidth=0.5)
    ax.set_title("Explainable AI (XAI): Top Acoustic Feature Contributions", fontsize=12, fontweight="bold")
    ax.set_xlabel("Permutation Importance (Accuracy Drop)", fontsize=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_snr_robustness(
    snr_levels: List[float],
    svm_acc: List[float],
    mlp_acc: List[float],
    output_path: Path,
) -> Path:
    """Plot SVM vs MLP accuracy degradation across noisy SNR (dB) conditions."""
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    ax.plot(snr_levels, [v * 100 for v in svm_acc], marker="o", linewidth=2.2, label="SVM (RBF)")
    ax.plot(snr_levels, [v * 100 for v in mlp_acc], marker="s", linewidth=2.2, label="MLP")
    ax.invert_xaxis()
    ax.set_ylim(40, 105)
    ax.set_xlabel("Signal-to-Noise Ratio (SNR dB) — Higher Noise ->", fontsize=10)
    ax.set_ylabel("Classification Accuracy (%)", fontsize=10)
    ax.set_title("Noise Resilience: Model Accuracy Across SNR Conditions", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", frameon=True)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
