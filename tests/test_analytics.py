"""Unit tests for result chart generation."""

from src.analytics import ChartSuiteGenerator


def test_chart_suite_generates_paper_charts(tmp_path):
    gen = ChartSuiteGenerator(tmp_path)
    paths = gen.generate_all(
        xai_importances=[("mfcc_1_mean", 0.14), ("spectral_centroid_mean", 0.11)],
        snr_levels=[30.0, 20.0, 10.0, 5.0],
        svm_snr_acc=[0.95, 0.91, 0.84, 0.76],
        mlp_snr_acc=[0.94, 0.89, 0.80, 0.71],
    )
    assert len(paths) == 4
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000
