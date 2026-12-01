"""Automated 5-second OpenCV video forensics recorder."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
import cv2

from src.forensics.hud_overlay import (
    draw_forensic_hud,
    generate_synthetic_camera_frame,
)


@dataclass
class EvidenceArtifact:
    """Paths and metadata of a captured forensic video evidence clip."""

    video_path: Path
    snapshot_path: Path
    duration_sec: float
    frame_count: int
    used_physical_camera: bool
    timestamp: str


class ForensicCameraRecorder:
    """Activates webcam via OpenCV to capture 5-second video evidence on scream alert."""

    def __init__(
        self,
        output_dir: Path,
        camera_index: int = 0,
        duration_sec: float = 5.0,
        fps: int = 20,
        width: int = 640,
        height: int = 480,
        allow_synthetic_fallback: bool = True,
    ) -> None:
        self.output_dir = output_dir
        self.camera_index = camera_index
        self.duration_sec = duration_sec
        self.fps = fps
        self.width = width
        self.height = height
        self.allow_synthetic_fallback = allow_synthetic_fallback

    def capture_evidence(
        self,
        location: str = "Rajarajeshwari Nagar, Bengaluru",
        zone: str = "WARNING ZONE",
        confidence: float = 0.865,
        simulate_only: bool = False,
    ) -> EvidenceArtifact:
        """Record a 5-second video clip and keyframe snapshot with forensic HUD overlay."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = self.output_dir / f"scream_evidence_{stamp}.mp4"
        snapshot_path = self.output_dir / f"scream_snapshot_{stamp}.jpg"

        cap: Optional[cv2.VideoCapture] = None
        used_physical = False
        if not simulate_only:
            cap = cv2.VideoCapture(self.camera_index)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                used_physical = True
            else:
                if cap is not None:
                    cap.release()
                cap = None
                if not self.allow_synthetic_fallback:
                    raise RuntimeError("No physical webcam available and synthetic fallback is disabled.")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, float(self.fps), (self.width, self.height))
        total_frames = max(1, int(self.duration_sec * self.fps))

        try:
            for idx in range(total_frames):
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        frame = generate_synthetic_camera_frame(self.width, self.height, idx)
                    else:
                        frame = cv2.resize(frame, (self.width, self.height))
                else:
                    frame = generate_synthetic_camera_frame(self.width, self.height, idx)

                annotated = draw_forensic_hud(
                    frame,
                    location=location,
                    zone=zone,
                    confidence=confidence,
                    frame_idx=idx,
                    total_frames=total_frames,
                )
                writer.write(annotated)
                if idx == 0:
                    cv2.imwrite(str(snapshot_path), annotated)
        finally:
            writer.release()
            if cap is not None:
                cap.release()

        return EvidenceArtifact(
            video_path=video_path,
            snapshot_path=snapshot_path,
            duration_sec=self.duration_sec,
            frame_count=total_frames,
            used_physical_camera=used_physical,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
