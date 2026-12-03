"""Research-grade Pareto efficiency, 5-fold CV Mean±Std, and category error analysis charts."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_research_charts(benchmark_json: Path, charts_dir: Path) -> list[Path]:
    """Generate 3 MS-grade research charts from ms_benchmark_results.json."""
    data = json.loads(benchmark_json.read_text(encoding="utf-8"))
    models = data["models"]
    cat_errors = data["category_error_analysis"]
    charts_dir.mkdir(parents=True, exist_ok=True)
    out_paths: list[Path] = []

    # 1. 5-Fold CV Mean ± Std Comparison (Accuracy & F1)
    names = [m["model"].upper().replace("_", "\n") for m in models]
    acc_m = [m["acc_mean"] for m in models]
    acc_s = [m["acc_std"] for m in models]
    f1_m = [m["f1_mean"] for m in models]
    f1_s = [m["f1_std"] for m in models]

    x = np.arange(len(models))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12.0, 5.6), dpi=150)
    b1 = ax.bar(x - w / 2, acc_m, w, yerr=acc_s, capsize=4, label="Accuracy (Mean ± Std)", color="#2563eb")
    b2 = ax.bar(x + w / 2, f1_m, w, yerr=f1_s, capsize=4, label="F1-Score (Mean ± Std)", color="#7c3aed")
    for bar, v in zip(b1, acc_m):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 3.2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    for bar, v in zip(b2, f1_m):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 3.2, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")

    ax.axhline(86.5, color="#dc2626", linestyle="--", linewidth=1.3, label="Paper Reference Accuracy (86.5%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title("5-Fold Stratified CV on 255 Real Audio Clips (Mean ± Std)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    p1 = charts_dir / "ms_5fold_cv_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    out_paths.append(p1)

    # 2. Pareto Trade-off: F1-Score vs CPU Inference Latency (bubble size = model size KB)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    for m in models:
        sz = max(60.0, min(900.0, m["size_kb"] * 0.6))
        ax.scatter(m["latency_ms"], m["f1_mean"], s=sz, alpha=0.78, edgecolors="#111827", linewidth=1.2)
        ax.annotate(
            f"{m['model'].upper()} ({m['size_kb']:.0f}KB)",
            (m["latency_ms"], m["f1_mean"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xscale("log")
    ax.set_xlabel("CPU Inference Latency (ms / sample, log scale) — Faster ←", fontsize=10)
    ax.set_ylabel("5-Fold CV F1-Score (%)", fontsize=10)
    ax.set_title("Edge Efficiency Pareto Frontier: F1-Score vs. Inference Latency", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.38)
    plt.tight_layout()
    p2 = charts_dir / "accuracy_vs_latency.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    out_paths.append(p2)

    # 3. Hard-Negative Error Analysis by Acoustic Category
    cats = sorted(cat_errors.keys(), key=lambda c: cat_errors[c]["error_rate_pct"])
    errs = [cat_errors[c]["error_rate_pct"] for c in cats]
    counts = [cat_errors[c]["count"] for c in cats]
    colors = ["#dc2626" if e >= 20.0 else ("#f59e0b" if e > 0 else "#16a34a") for e in errs]

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=150)
    bars = ax.barh([f"{c} (n={n})" for c, n in zip(cats, counts)], errs, color=colors, edgecolor="#1f2937", linewidth=0.5)
    for bar, e in zip(bars, errs):
        ax.text(e + 1.0, bar.get_y() + bar.get_height() / 2, f"{e:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, max(errs) + 12)
    ax.set_xlabel("Error Rate (%)", fontsize=10)
    ax.set_title(f"Error Analysis by Real Acoustic Category ({data['best_model'].upper()})", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    p3 = charts_dir / "error_analysis_by_category.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    out_paths.append(p3)

    return out_paths


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    paths = generate_research_charts(root / "reports" / "ms_benchmark_results.json", root / "reports" / "charts")
    print("Generated research charts:", [p.name for p in paths])
