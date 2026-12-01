"""Main CLI entrypoint for Smart Acoustic Vigilance."""

import argparse
from pathlib import Path

from src.pipeline_runner import SmartAcousticVigilanceApp
from src.ui import AudioRecognitionDashboard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smart Acoustic Vigilance: AI-Driven Scream Detection & Video Forensics"
    )
    parser.add_argument("--train", action="store_true", help="Train and benchmark SVM, MLP, RF, KNN, Hybrid models")
    parser.add_argument("--charts", action="store_true", help="Generate all publication & evaluation charts")
    parser.add_argument("--dashboard", action="store_true", help="Launch the Audio Recognition Dashboard GUI")
    parser.add_argument("--analyze", type=str, default="", help="Analyze a .wav file for scream detection")
    parser.add_argument("--simulate-sos", action="store_true", help="Simulate an end-to-end SOS video + alert response")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    app = SmartAcousticVigilanceApp()

    bundle = None
    if args.train or args.charts:
        bundle = app.train_models()
        for name, rep in bundle.reports.items():
            summary = rep.to_summary_dict()
            print(
                f"[{name.upper():14s}] Acc={summary['accuracy']:5.2f}% | "
                f"Prec={summary['precision']:5.2f}% | Rec={summary['recall']:5.2f}% | "
                f"F1={summary['f1_score']:5.2f}% | FPR={summary['false_positive_rate']:5.2f}%"
            )

    if args.charts and bundle is not None:
        paths = app.generate_charts(bundle)
        print(f"Saved {len(paths)} charts to {app.config.paths.charts_dir}")

    if args.analyze:
        result = app.analyze_wav(Path(args.analyze))
        print(f"Prediction: {result.label} (confidence={result.confidence:.2%}, model={result.model_name})")

    if args.simulate_sos:
        outcome = app.trigger_sos_response(confidence=0.89, simulate_camera=True)
        print(f"Evidence saved: {outcome['evidence'].video_path}")
        print(f"Alert status: {outcome['alert'].delivery_status}")

    if args.dashboard:
        predictor = app.load_predictor()
        dash = AudioRecognitionDashboard(
            location_name=app.location.short_name,
            maps_url=app.location.google_maps_url(),
            zone_name=app.location.zone,
            secret_question=app.question_mgr.question,
            on_analyze_file=lambda p: app.analyze_wav(Path(p)),
            on_verify_answer=lambda ans, elapsed: app.verifier.submit_answer(ans, elapsed).value,
            on_trigger_alert=lambda conf: (
                f"SOS Sent! Video: {app.trigger_sos_response(conf, simulate_camera=True)['evidence'].video_path.name}"
            ),
        )
        dash.run()


if __name__ == "__main__":
    main()
