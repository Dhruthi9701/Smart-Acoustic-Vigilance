"""Automated OpenCV video forensics package."""

from src.forensics.hud_overlay import (
    draw_forensic_hud,
    generate_synthetic_camera_frame,
)
from src.forensics.recorder import EvidenceArtifact, ForensicCameraRecorder

__all__ = [
    "EvidenceArtifact",
    "ForensicCameraRecorder",
    "draw_forensic_hud",
    "generate_synthetic_camera_frame",
]
