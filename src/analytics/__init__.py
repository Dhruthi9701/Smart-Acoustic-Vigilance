"""Analytics and publication-ready result charts package."""

from src.analytics.acoustic_charts import (
    plot_preprocessing_stages,
    plot_scream_vs_nonscream_spectrogram,
    plot_snr_robustness,
    plot_xai_feature_importance,
)
from src.analytics.generator import ChartSuiteGenerator
from src.analytics.monthly_metrics import plot_monthly_metrics
from src.analytics.performance_charts import (
    plot_confusion_matrices,
    plot_model_comparison,
    plot_paper_table_ii_metrics,
    plot_roc_and_pr_curves,
)

__all__ = [
    "ChartSuiteGenerator",
    "plot_confusion_matrices",
    "plot_model_comparison",
    "plot_monthly_metrics",
    "plot_paper_table_ii_metrics",
    "plot_preprocessing_stages",
    "plot_roc_and_pr_curves",
    "plot_scream_vs_nonscream_spectrogram",
    "plot_snr_robustness",
    "plot_xai_feature_importance",
]
