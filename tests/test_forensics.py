"""Unit tests for automated OpenCV forensic video recording."""

from src.forensics import ForensicCameraRecorder


def test_capture_evidence_creates_video_and_snapshot(tmp_path):
    recorder = ForensicCameraRecorder(
        output_dir=tmp_path,
        duration_sec=1.0,
        fps=10,
        width=320,
        height=240,
    )
    artifact = recorder.capture_evidence(
        location="Rajarajeshwari Nagar, Bengaluru",
        zone="WARNING ZONE",
        confidence=0.89,
        simulate_only=True,
    )
    assert artifact.video_path.exists()
    assert artifact.video_path.stat().st_size > 0
    assert artifact.snapshot_path.exists()
    assert artifact.frame_count == 10
