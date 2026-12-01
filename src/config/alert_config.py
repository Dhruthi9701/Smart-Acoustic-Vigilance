"""Alerting, geolocation, forensics, and verification configuration."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class AlertConfig:
    """Settings for camera forensics, geolocation, email alerts, and verification."""

    default_location_name: str = "Rajarajeshwari Nagar, Bengaluru"
    default_full_address: str = (
        "Uttarhalli Main Rd, 5th Stage, Rajarajeshwari Nagar, "
        "Bengaluru, Karnataka 560098"
    )
    default_latitude: float = 12.9056
    default_longitude: float = 77.5177
    default_zone: str = "WARNING ZONE"

    video_duration_sec: float = 5.0
    video_fps: int = 20
    video_width: int = 640
    video_height: int = 480
    camera_index: int = 0

    verification_timeout_sec: float = 15.0
    default_secret_question: str = "What is your preset safety code?"
    default_secret_answer: str = "safe123"

    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    sender_email: str = ""
    sender_password: str = ""
    recipient_emails: List[str] = field(default_factory=lambda: ["emergency-contact@example.com"])
    offline_outbox_enabled: bool = True
