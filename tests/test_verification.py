"""Unit tests for the secret question verification state machine."""

from src.verification import (
    SecretQuestionManager,
    VerificationState,
    VerificationStateMachine,
)


def test_non_scream_continues_monitoring():
    sm = VerificationStateMachine()
    state = sm.on_detection(is_scream=False, confidence=0.12)
    assert state == VerificationState.MONITORING


def test_scream_with_correct_answer_triggers_no_alert():
    qm = SecretQuestionManager()
    qm.set_question_and_answer("Favorite city?", "Bengaluru")
    sm = VerificationStateMachine(question_manager=qm)

    assert sm.on_detection(is_scream=True, confidence=0.91) == VerificationState.AWAITING_VERIFICATION
    assert sm.submit_answer("bengaluru", elapsed_sec=2.0) == VerificationState.NO_ALERT
    assert sm.resume_monitoring() == VerificationState.MONITORING


def test_scream_with_wrong_answer_or_timeout_triggers_alert():
    sm = VerificationStateMachine(timeout_sec=10.0)
    sm.on_detection(is_scream=True, confidence=0.88)
    assert sm.submit_answer("wrong_code", elapsed_sec=1.0) == VerificationState.ALERT_TRIGGERED

    sm.resume_monitoring()
    sm.on_detection(is_scream=True, confidence=0.95)
    assert sm.submit_answer("safe123", elapsed_sec=12.0) == VerificationState.ALERT_TRIGGERED
