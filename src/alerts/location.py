"""Geolocation, Google Maps link builder, and safety zone classification."""

from dataclasses import dataclass
from urllib.parse import quote_plus


@dataclass
class LocationProfile:
    """Represents the surveillance node's physical location and risk zone."""

    short_name: str = "Rajarajeshwari Nagar, Bengaluru"
    full_address: str = (
        "Uttarhalli Main Rd, 5th Stage, Rajarajeshwari Nagar, "
        "Bengaluru, Karnataka 560098"
    )
    latitude: float = 12.9056
    longitude: float = 77.5177
    zone: str = "WARNING ZONE"

    def google_maps_url(self) -> str:
        """Build a clickable Google Maps URL for the address."""
        encoded = quote_plus(self.full_address)
        return f"https://www.google.com/maps/place/{encoded}"

    def coordinates_url(self) -> str:
        """Build a coordinate-based Google Maps URL."""
        return f"https://maps.google.com/?q={self.latitude:.6f},{self.longitude:.6f}"


def classify_zone(scream_count_recent: int, confidence: float = 0.0) -> str:
    """Classify area safety zone based on recent SOS activations and confidence."""
    if scream_count_recent >= 2 or confidence >= 0.90:
        return "DANGER ZONE"
    if scream_count_recent == 1 or confidence >= 0.65:
        return "WARNING ZONE"
    return "SAFE ZONE"
