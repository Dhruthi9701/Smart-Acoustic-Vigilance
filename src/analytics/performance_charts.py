"""Performance metric charts: Table II, Model Comparison, Confusion Matrix, ROC & PR curves."""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_paper_table_ii_metrics(output_path: Path) -> Path:
    """Visualize Table II performance metrics of the Human Scream Detection Model."""
    metrics = ["Accuracy", "Precision", "Recall\n(Sensitivity)", "F1-Score", "False Positive\nRate"]
    values = [86.5, 80.2, 88.7, 89.4, 5.6]
    colors = ["#2563eb", "#0891b2", "#16a34a", "#7c3aed", "#dc2626"]

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=150)
    bars = ax.bar(metrics, values, color=colors, width=0.58, edgecolor="#1f2937", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage (%)", fontsize=10)
    ax.set_title("Table II: Human Scream Detection Model Performance Metrics", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_model_comparison(reports: Dict[str, Any], output_path: Path) -> Path:
    """Grouped bar chart comparing SVM, MLP, RF, KNN, and Hybrid CNN-SVM."""
    model_names = list(reports.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(model_names))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12.5, 5.8), dpi=150)

    for idx, (m_key, m_label) in enumerate(zip(metric_keys, labels)):
        vals = [getattr(reports[m], m_key) * 100.0 for m in model_names]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=m_label)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=45,
            )

    display_names = [m.upper().replace("_", "\n") for m in model_names]
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title("Classifier Benchmark Comparison (All 7 Models)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_confusion_matrices(reports: Dict[str, Any], output_path: Path) -> Path:
    """Plot side-by-side confusion matrix heatmaps for evaluated classifiers."""
    names = list(reports.keys())[:4]
    cols = len(names)
    fig, axes = plt.subplots(1, cols, figsize=(4.2 * cols, 4.0), dpi=150)
    if cols == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        cm = np.array(reports[name].confusion_matrix)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Non-Scream", "Scream"],
            yticklabels=["Non-Scream", "Scream"],
            ax=ax,
        )
        ax.set_title(f"{name.upper()} (Acc: {reports[name].accuracy * 100:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices Across Classifiers", fontsize=12, fontweight="bold")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_roc_and_pr_curves(reports: Dict[str, Any], output_path: Path) -> Path:
    """Plot ROC and Precision-Recall curves for all evaluated classifiers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    for name, rep in reports.items():
        ax1.plot(rep.fpr_curve, rep.tpr_curve, linewidth=2.0, label=f"{name.upper()} (AUC={rep.roc_auc:.3f})")
        ax2.plot(rep.pr_recall, rep.pr_precision, linewidth=2.0, label=name.upper())

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax1.set_title("ROC Curves", fontsize=11, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_title("Precision-Recall Curves", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("Discrimination & Precision-Recall Analysis", fontsize=12, fontweight="bold")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
