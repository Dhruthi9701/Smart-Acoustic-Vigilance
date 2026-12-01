"""Quick non-interactive demo script exercising detection, verification, and SOS response."""

from src.pipeline_runner import SmartAcousticVigilanceApp
from src.verification import VerificationState


def main() -> None:
    app = SmartAcousticVigilanceApp()
    bundle = app.train_models(n_per_class=40)
    print(f"Best trained model: {bundle.best_model_name}")

    # Case 1: Correct secret answer -> No Alert
    app.verifier.on_detection(is_scream=True, confidence=0.88)
    s1 = app.verifier.submit_answer("safe123", elapsed_sec=2.0)
    print(f"Case 1 (correct answer): {s1.value}")
    assert s1 == VerificationState.NO_ALERT
    app.verifier.resume_monitoring()

    # Case 2: Wrong secret answer -> Alert System + 5s Video + Email Outbox
    app.verifier.on_detection(is_scream=True, confidence=0.92)
    s2 = app.verifier.submit_answer("wrong", elapsed_sec=1.5)
    print(f"Case 2 (wrong answer): {s2.value}")
    assert s2 == VerificationState.ALERT_TRIGGERED
    res = app.trigger_sos_response(confidence=0.92, simulate_camera=True)
    print(f"SOS Evidence: {res['evidence'].video_path} | Alert: {res['alert'].delivery_status}")


if __name__ == "__main__":
    main()
