"""Unit tests for geolocation, zone classification, and alert delivery."""

from src.alerts import AlertNotifier, LocationProfile, classify_zone


def test_location_profile_and_zone_classification():
    loc = LocationProfile()
    url = loc.google_maps_url()
    assert "google.com/maps/place/" in url
    assert "Rajarajeshwari" in url
    assert classify_zone(0, confidence=0.2) == "SAFE ZONE"
    assert classify_zone(1, confidence=0.7) == "WARNING ZONE"
    assert classify_zone(2, confidence=0.95) == "DANGER ZONE"


def test_offline_alert_notifier_writes_audit_log(tmp_path):
    dummy_video = tmp_path / "evidence.mp4"
    dummy_video.write_bytes(b"fake_mp4_bytes")

    notifier = AlertNotifier(outbox_dir=tmp_path)
    record = notifier.send_alert(
        recipients=["contact@example.com"],
        timestamp="2025-12-01 13:46:01",
        location=LocationProfile(),
        confidence=0.89,
        video_path=dummy_video,
    )
    assert record.delivery_status == "queued_offline"
    assert (tmp_path / "alert_history.jsonl").exists()
