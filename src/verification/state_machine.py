"""Verification state machine matching the paper's Scream Detection & Verification Dataflow."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional

from src.verification.secret_question import SecretQuestionManager


class VerificationState(str, Enum):
    """States in the Scream Detection -> Secret Question -> Alert/Resume flow."""

    MONITORING = "Continue Monitoring"
    AWAITING_VERIFICATION = "Ask Secret Question"
    NO_ALERT = "No Alert"
    ALERT_TRIGGERED = "Alert System"


@dataclass
class VerificationEvent:
    """Audit record for a single verification decision."""

    timestamp: str
    is_scream_detected: bool
    confidence: float
    outcome: VerificationState
    reason: str


class VerificationStateMachine:
    """Implements: Scream Detected? -> Ask Secret Question -> Answer Correct? -> No Alert / Alert System."""

    def __init__(
        self,
        question_manager: Optional[SecretQuestionManager] = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.question_manager = question_manager or SecretQuestionManager()
        self.timeout_sec = timeout_sec
        self.state: VerificationState = VerificationState.MONITORING
        self.history: List[VerificationEvent] = []
        self._pending_confidence: float = 0.0

    def on_detection(self, is_scream: bool, confidence: float) -> VerificationState:
        """Handle a model prediction event."""
        if not is_scream:
            self.state = VerificationState.MONITORING
            return self.state

        self._pending_confidence = confidence
        self.state = VerificationState.AWAITING_VERIFICATION
        return self.state

    def submit_answer(
        self, answer: Optional[str], elapsed_sec: float = 0.0
    ) -> VerificationState:
        """Evaluate user response or timeout to decide between No Alert and Alert System."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if elapsed_sec > self.timeout_sec or answer is None:
            self.state = VerificationState.ALERT_TRIGGERED
            self.history.append(
                VerificationEvent(
                    timestamp=ts,
                    is_scream_detected=True,
                    confidence=self._pending_confidence,
                    outcome=VerificationState.ALERT_TRIGGERED,
                    reason="Verification timeout or no response",
                )
            )
            return self.state

        if self.question_manager.verify(answer):
            self.state = VerificationState.NO_ALERT
            self.history.append(
                VerificationEvent(
                    timestamp=ts,
                    is_scream_detected=True,
                    confidence=self._pending_confidence,
                    outcome=VerificationState.NO_ALERT,
                    reason="Preset secret answer verified",
                )
            )
            return self.state

        self.state = VerificationState.ALERT_TRIGGERED
        self.history.append(
            VerificationEvent(
                timestamp=ts,
                is_scream_detected=True,
                confidence=self._pending_confidence,
                outcome=VerificationState.ALERT_TRIGGERED,
                reason="Incorrect secret answer",
            )
        )
        return self.state

    def resume_monitoring(self) -> VerificationState:
        """Return to background monitoring after handling an event."""
        self.state = VerificationState.MONITORING
        self._pending_confidence = 0.0
        return self.state
