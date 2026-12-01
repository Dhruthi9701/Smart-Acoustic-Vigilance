"""Unit tests for SNR noise robustness benchmarking."""

from src.config import PathConfig, SystemConfig
from src.pipeline_runner import SmartAcousticVigilanceApp


def test_snr_robustness_returns_accuracies(tmp_path):
    app = SmartAcousticVigilanceApp(config=SystemConfig(paths=PathConfig(root=tmp_path)))
    bundle = app.train_models(n_per_class=20)
    snrs, svm_acc, mlp_acc = app.benchmark_snr_robustness(bundle)
    assert snrs == [30.0, 20.0, 10.0, 5.0, 0.0]
    assert len(svm_acc) == 5
    assert len(mlp_acc) == 5
    assert svm_acc[0] >= 0.80
