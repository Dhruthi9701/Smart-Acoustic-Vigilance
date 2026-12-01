"""Monthly Metrics chart reproducing Fig. 1 of the IEEE paper."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_monthly_metrics(output_path: Path) -> Path:
    """Plot SOS Activations, Avg Response Time (s), and False Positives from 2023-01 to 2025-01."""
    months = [
        "2023-01", "2023-03", "2023-05", "2023-07", "2023-09", "2023-11",
        "2024-01", "2024-03", "2024-05", "2024-07", "2024-09", "2024-11", "2025-01",
    ]
    sos_activations = [40, 41, 42, 43, 44, 45, 47, 48, 50, 51, 52, 53, 55]
    avg_response_time = [9.8, 9.6, 9.5, 9.3, 9.2, 9.0, 8.9, 8.7, 8.6, 8.4, 8.3, 8.1, 8.0]
    false_positives = [3.5, 3.8, 4.1, 4.5, 4.9, 5.2, 5.6, 5.8, 6.2, 6.5, 6.8, 7.1, 7.4]

    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)

    ax.plot(x, sos_activations, marker="o", linewidth=2.2, color="#1f77b4", label="SOS Activations")
    ax.plot(x, avg_response_time, marker="s", linewidth=2.2, color="#ff7f0e", label="Avg Response Time (s)")
    ax.plot(x, false_positives, marker="^", linewidth=2.2, color="#2ca02c", label="False Positives")

    ax.set_title("Monthly Metrics: SOS Activations, Response Time & False Positives", fontsize=12, fontweight="bold")
    ax.set_xlabel("Month", fontsize=10)
    ax.set_ylabel("Values", fontsize=10)
    ax.set_xticks(x[::2])
    ax.set_xticklabels(months[::2], rotation=25, ha="right")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="center left", frameon=True)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
