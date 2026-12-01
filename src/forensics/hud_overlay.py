"""Forensic HUD overlay renderer for OpenCV video frames."""

from datetime import datetime
import cv2
import numpy as np


def draw_forensic_hud(
    frame: np.ndarray,
    location: str,
    zone: str,
    confidence: float,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """Overlay timestamp, location, zone, confidence, and REC badge onto an OpenCV BGR frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    # Top translucent dark banner
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, 68), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0, annotated)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        annotated,
        f"SAV FORENSIC EVIDENCE | {ts}",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"LOC: {location[:48]} | ZONE: {zone} | CONF: {confidence:.1%}",
        (12, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 215, 255),
        1,
        cv2.LINE_AA,
    )

    # Recording indicator
    cv2.circle(annotated, (w - 82, 20), 7, (0, 0, 255), -1)
    cv2.putText(
        annotated,
        f"REC {frame_idx + 1}/{total_frames}",
        (w - 70, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


def generate_synthetic_camera_frame(width: int = 640, height: int = 480, frame_idx: int = 0) -> np.ndarray:
    """Generate a fallback forensic surveillance frame when no physical webcam is attached."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (24, 28, 36)
    cv2.putText(
        frame,
        "CAMERA FEED (SIMULATED SURVEILLANCE MODE)",
        (95, height // 2 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (180, 195, 210),
        1,
        cv2.LINE_AA,
    )
    # Subtle animated scanline to distinguish frames
    y_pos = 80 + (frame_idx * 7) % max(1, height - 120)
    cv2.line(frame, (30, y_pos), (width - 30, y_pos), (50, 90, 130), 1)
    return frame
