"""Geolocation, zone classification, and email alerting package."""

from src.alerts.email_template import build_scream_alert_email
from src.alerts.location import LocationProfile, classify_zone
from src.alerts.notifier import AlertNotifier, AlertRecord

__all__ = [
    "AlertNotifier",
    "AlertRecord",
    "LocationProfile",
    "build_scream_alert_email",
    "classify_zone",
]
