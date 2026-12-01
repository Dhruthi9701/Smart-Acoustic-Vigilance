"""Audio Recognition Dashboard UI package."""

from src.ui.auth import AuthManager
from src.ui.dashboard import AudioRecognitionDashboard
from src.ui.verification_dialog import prompt_secret_question

__all__ = [
    "AudioRecognitionDashboard",
    "AuthManager",
    "prompt_secret_question",
]
