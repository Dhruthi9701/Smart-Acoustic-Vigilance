"""Email alert templates matching Fig. 3 (Scream Detected - Evidence Attached)."""

from typing import Tuple

from src.alerts.location import LocationProfile


def build_scream_alert_email(
    timestamp: str,
    location: LocationProfile,
    confidence: float,
    video_duration_sec: float = 5.0,
) -> Tuple[str, str, str]:
    """Return (subject, plain_text_body, html_body) for a scream SOS email."""
    subject = "Scream Detected - Evidence Attached"
    maps_url = location.google_maps_url()

    plain_body = (
        "SCREAM DETECTED!\n\n"
        f"Time: {timestamp}\n\n"
        "Location:\n"
        f"{location.full_address}\n\n"
        "Google Maps Link:\n"
        f"{maps_url}\n\n"
        f"Zone Status: {location.zone} (Confidence: {confidence:.1%})\n\n"
        f"A {int(round(video_duration_sec))}-second video is attached as evidence.\n"
    )

    html_body = f"""
    <html>
      <body style="font-family: Arial, sans-serif; color: #202124; line-height: 1.5;">
        <h2 style="color: #d93025;">&#128680; SCREAM DETECTED!</h2>
        <p><strong>Time:</strong> {timestamp}</p>
        <p><strong>Location:</strong><br>{location.full_address}</p>
        <p><strong>Zone:</strong> {location.zone} &nbsp;|&nbsp;
           <strong>Confidence:</strong> {confidence:.1%}</p>
        <p><strong>Google Maps Link:</strong><br>
           <a href="{maps_url}">{maps_url}</a></p>
        <p>A {int(round(video_duration_sec))}-second video is attached as evidence.</p>
      </body>
    </html>
    """.strip()

    return subject, plain_body, html_body
