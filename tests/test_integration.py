"""End-to-end integration tests across all Smart Acoustic Vigilance modules."""

from src.config import PathConfig, SystemConfig
from src.pipeline_runner import SmartAcousticVigilanceApp
from src.verification import VerificationState


def test_full_end_to_end_pipeline(tmp_path):
    cfg = SystemConfig(paths=PathConfig(root=tmp_path))
    cfg.alert.video_duration_sec = 0.5
    cfg.alert.video_fps = 10
    app = SmartAcousticVigilanceApp(config=cfg)

    bundle = app.train_models(n_per_class=25)
    assert "svm" in bundle.reports
    assert "mlp" in bundle.reports
    assert bundle.reports[bundle.best_model_name].accuracy >= 0.85

    charts = app.generate_charts(bundle)
    assert len(charts) == 9
    for chart in charts:
        assert chart.exists()

    # Verify Scream -> Wrong Answer -> SOS Video + Offline Alert
    state = app.verifier.on_detection(is_scream=True, confidence=0.91)
    assert state == VerificationState.AWAITING_VERIFICATION
    assert app.verifier.submit_answer("wrong_answer", elapsed_sec=1.0) == VerificationState.ALERT_TRIGGERED

    sos = app.trigger_sos_response(confidence=0.91, simulate_camera=True)
    assert sos["evidence"].video_path.exists()
    assert sos["alert"].delivery_status == "queued_offline"
