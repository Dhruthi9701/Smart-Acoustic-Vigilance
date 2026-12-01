"""Unit tests for XAI feature attribution and CSV export."""

from src.analytics.dashboard_summary import export_metrics_csv
from src.config import PathConfig, SystemConfig
from src.pipeline_runner import SmartAcousticVigilanceApp


def test_xai_and_csv_export(tmp_path):
    app = SmartAcousticVigilanceApp(config=SystemConfig(paths=PathConfig(root=tmp_path)))
    bundle = app.train_models(n_per_class=20)
    assert len(bundle.xai_importances) > 0
    csv_path = export_metrics_csv(bundle.reports, tmp_path / "metrics.csv")
    assert csv_path.exists()
    content = csv_path.read_text(encoding="utf-8")
    assert "svm" in content and "mlp" in content
