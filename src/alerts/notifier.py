"""SOS email notifier with 5-second video attachment and offline audit outbox."""

from dataclasses import asdict, dataclass
from email.message import EmailMessage
import json
from pathlib import Path
import smtplib
from typing import List, Optional

from src.alerts.email_template import build_scream_alert_email
from src.alerts.location import LocationProfile


@dataclass
class AlertRecord:
    """Audit record of a dispatched or queued SOS alert."""

    timestamp: str
    recipients: List[str]
    subject: str
    location: str
    zone: str
    maps_url: str
    confidence: float
    attachment_path: Optional[str]
    delivery_status: str


class AlertNotifier:
    """Sends emergency SOS emails with attached video evidence or logs to offline outbox."""

    def __init__(
        self,
        smtp_host: str = "smtp.gmail.com",
        smtp_port: int = 587,
        sender_email: str = "",
        sender_password: str = "",
        outbox_dir: Optional[Path] = None,
    ) -> None:
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.sender_email = sender_email
        self.sender_password = sender_password
        self.outbox_dir = outbox_dir

    def send_alert(
        self,
        recipients: List[str],
        timestamp: str,
        location: LocationProfile,
        confidence: float,
        video_path: Optional[Path] = None,
        video_duration_sec: float = 5.0,
    ) -> AlertRecord:
        """Dispatch SOS email via SMTP or persist to local outbox when SMTP is unconfigured."""
        subject, plain_body, html_body = build_scream_alert_email(
            timestamp=timestamp,
            location=location,
            confidence=confidence,
            video_duration_sec=video_duration_sec,
        )

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.sender_email or "sav-alert@smart-acoustic-vigilance.local"
        msg["To"] = ", ".join(recipients)
        msg.set_content(plain_body)
        msg.add_alternative(html_body, subtype="html")

        if video_path is not None and video_path.exists():
            data = video_path.read_bytes()
            msg.add_attachment(
                data,
                maintype="video",
                subtype="mp4",
                filename=video_path.name,
            )

        status = "queued_offline"
        if self.sender_email and self.sender_password:
            try:
                with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
                    server.starttls()
                    server.login(self.sender_email, self.sender_password)
                    server.send_message(msg)
                status = "sent_smtp"
            except Exception as exc:  # pragma: no cover - network dependent
                status = f"smtp_failed_queued ({exc})"

        record = AlertRecord(
            timestamp=timestamp,
            recipients=recipients,
            subject=subject,
            location=location.full_address,
            zone=location.zone,
            maps_url=location.google_maps_url(),
            confidence=confidence,
            attachment_path=str(video_path) if video_path else None,
            delivery_status=status,
        )

        if self.outbox_dir is not None:
            self.outbox_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.outbox_dir / "alert_history.jsonl"
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(record)) + "\n")

        return record
