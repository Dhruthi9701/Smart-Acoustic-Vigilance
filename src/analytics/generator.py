"""Orchestrator to generate the complete set of project result charts."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.analytics.acoustic_charts import (
    plot_preprocessing_stages,
    plot_scream_vs_nonscream_spectrogram,
    plot_snr_robustness,
    plot_xai_feature_importance,
)
from src.analytics.monthly_metrics import plot_monthly_metrics
from src.analytics.performance_charts import (
    plot_confusion_matrices,
    plot_model_comparison,
    plot_paper_table_ii_metrics,
    plot_roc_and_pr_curves,
)


class ChartSuiteGenerator:
    """Generates all publication and evaluation charts into reports/charts/."""

    def __init__(self, charts_dir: Path) -> None:
        self.charts_dir = charts_dir
        self.charts_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(
        self,
        reports: Optional[Dict[str, Any]] = None,
        xai_importances: Optional[List[Tuple[str, float]]] = None,
        sample_rate: int = 22050,
        raw_wave: Optional[np.ndarray] = None,
        bandpass_wave: Optional[np.ndarray] = None,
        denoised_wave: Optional[np.ndarray] = None,
        scream_mel: Optional[np.ndarray] = None,
        nonscream_mel: Optional[np.ndarray] = None,
        snr_levels: Optional[List[float]] = None,
        svm_snr_acc: Optional[List[float]] = None,
        mlp_snr_acc: Optional[List[float]] = None,
    ) -> List[Path]:
        """Generate all available charts and return list of saved PNG paths."""
        generated: List[Path] = []
        generated.append(plot_monthly_metrics(self.charts_dir / "fig1_monthly_metrics.png"))
        generated.append(plot_paper_table_ii_metrics(self.charts_dir / "table2_paper_metrics.png"))

        if reports:
            generated.append(plot_model_comparison(reports, self.charts_dir / "model_comparison.png"))
            generated.append(plot_confusion_matrices(reports, self.charts_dir / "confusion_matrices.png"))
            generated.append(plot_roc_and_pr_curves(reports, self.charts_dir / "roc_and_pr_curves.png"))

        if xai_importances:
            generated.append(plot_xai_feature_importance(xai_importances, self.charts_dir / "xai_feature_importance.png"))

        if raw_wave is not None and bandpass_wave is not None and denoised_wave is not None:
            generated.append(
                plot_preprocessing_stages(
                    raw_wave,
                    bandpass_wave,
                    denoised_wave,
                    sample_rate,
                    self.charts_dir / "preprocessing_stages.png",
                )
            )

        if scream_mel is not None and nonscream_mel is not None:
            generated.append(
                plot_scream_vs_nonscream_spectrogram(
                    scream_mel,
                    nonscream_mel,
                    self.charts_dir / "spectrogram_comparison.png",
                )
            )

        if snr_levels and svm_snr_acc and mlp_snr_acc:
            generated.append(
                plot_snr_robustness(
                    snr_levels,
                    svm_snr_acc,
                    mlp_snr_acc,
                    self.charts_dir / "snr_noise_robustness.png",
                )
            )

        return generated
