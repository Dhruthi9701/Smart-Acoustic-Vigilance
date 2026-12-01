"""End-to-end Smart Acoustic Vigilance application orchestrator."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from src.alerts import AlertNotifier, LocationProfile, classify_zone
from src.analytics import ChartSuiteGenerator
from src.config import SystemConfig
from src.features import AcousticFeatureExtractor, compute_mel_spectrogram
from src.forensics import ForensicCameraRecorder
from src.models import (
    ModelTrainer,
    ScreamPredictor,
    TrainingBundle,
    generate_synthetic_dataset,
    load_wav_dataset,
)
from src.preprocessing import AudioPreprocessor, add_gaussian_noise
from src.utils import get_logger, load_wav, local_timestamp_str
from src.verification import SecretQuestionManager, VerificationStateMachine


class SmartAcousticVigilanceApp:
    """Integrates preprocessing, feature extraction, ML models, verification, forensics, alerts, and charts."""

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config or SystemConfig()
        self.config.paths.ensure_all()
        self.logger = get_logger("SAV", log_dir=self.config.paths.logs_dir)

        self.preprocessor = AudioPreprocessor(
            sample_rate=self.config.audio.sample_rate,
            target_duration_sec=self.config.audio.duration_sec,
            low_hz=self.config.audio.bandpass_low_hz,
            high_hz=self.config.audio.bandpass_high_hz,
            bandpass_order=self.config.audio.bandpass_order,
            silence_top_db=self.config.audio.silence_threshold_db,
            target_peak=self.config.audio.normalize_target_peak,
            use_spectral_subtraction=self.config.audio.enable_spectral_subtraction,
        )
        self.extractor = AcousticFeatureExtractor(
            sample_rate=self.config.audio.sample_rate,
            n_mfcc=self.config.features.n_mfcc,
            n_mels=self.config.features.n_mels,
            n_fft=self.config.features.n_fft,
            hop_length=self.config.features.hop_length,
            rolloff_percent=self.config.features.rolloff_percent,
            n_chroma=self.config.features.n_chroma,
            wavelet_level=self.config.features.wavelet_level,
            include_deltas=self.config.features.include_deltas,
        )
        self.location = LocationProfile(
            short_name=self.config.alert.default_location_name,
            full_address=self.config.alert.default_full_address,
            latitude=self.config.alert.default_latitude,
            longitude=self.config.alert.default_longitude,
            zone=self.config.alert.default_zone,
        )
        self.question_mgr = SecretQuestionManager(
            question=self.config.alert.default_secret_question
        )
        self.question_mgr.set_answer(self.config.alert.default_secret_answer)
        self.verifier = VerificationStateMachine(
            question_manager=self.question_mgr,
            timeout_sec=self.config.alert.verification_timeout_sec,
        )
        self.recorder = ForensicCameraRecorder(
            output_dir=self.config.paths.evidence_dir,
            camera_index=self.config.alert.camera_index,
            duration_sec=self.config.alert.video_duration_sec,
            fps=self.config.alert.video_fps,
            width=self.config.alert.video_width,
            height=self.config.alert.video_height,
        )
        self.notifier = AlertNotifier(
            smtp_host=self.config.alert.smtp_host,
            smtp_port=self.config.alert.smtp_port,
            sender_email=self.config.alert.sender_email,
            sender_password=self.config.alert.sender_password,
            outbox_dir=self.config.paths.reports_dir,
        )

    def train_models(self, n_per_class: int = 100) -> TrainingBundle:
        """Train SVM, MLP, RF, KNN, and Hybrid CNN-SVM on real + synthetic data."""
        samples = load_wav_dataset(self.config.paths.samples_dir, sample_rate=self.config.audio.sample_rate)
        if len(samples) < 20:
            self.logger.info("Generating synthetic acoustic dataset (%d per class)...", n_per_class)
            samples = generate_synthetic_dataset(
                n_screams=n_per_class,
                n_non_screams=n_per_class,
                sample_rate=self.config.audio.sample_rate,
                duration_sec=self.config.audio.duration_sec,
                seed=self.config.model.random_state,
            )

        trainer = ModelTrainer(
            preprocess_fn=self.preprocessor.process,
            extract_fn=self.extractor.extract,
            feature_names=self.extractor.get_feature_names(),
            random_state=self.config.model.random_state,
        )
        bundle = trainer.train_and_evaluate(
            samples=samples,
            model_names=self.config.model.supported_models,
            test_size=self.config.model.test_size,
            save_dir=self.config.paths.models_dir,
        )
        self.logger.info("Training complete. Best model: %s", bundle.best_model_name)
        return bundle

    def benchmark_snr_robustness(self, bundle: TrainingBundle) -> tuple[List[float], List[float], List[float]]:
        """Evaluate SVM and MLP accuracy across SNR levels (30 dB down to 0 dB)."""
        snr_levels = [30.0, 20.0, 10.0, 5.0, 0.0]
        test_samples = generate_synthetic_dataset(
            n_screams=25,
            n_non_screams=25,
            sample_rate=self.config.audio.sample_rate,
            duration_sec=self.config.audio.duration_sec,
            seed=99,
        )
        svm_acc: List[float] = []
        mlp_acc: List[float] = []
        y_true = np.array([s.label for s in test_samples], dtype=np.int64)

        for snr in snr_levels:
            feats = np.vstack(
                [
                    self.extractor.extract(
                        self.preprocessor.process(add_gaussian_noise(s.waveform, snr_db=snr, seed=42))
                    )
                    for s in test_samples
                ]
            )
            svm_pred = bundle.models["svm"].predict(feats)
            mlp_pred = bundle.models["mlp"].predict(feats)
            svm_acc.append(float(np.mean(svm_pred == y_true)))
            mlp_acc.append(float(np.mean(mlp_pred == y_true)))

        return snr_levels, svm_acc, mlp_acc

    def generate_charts(self, bundle: TrainingBundle) -> List[Path]:
        """Generate all result and diagnostic charts into reports/charts/."""
        demo_samples = generate_synthetic_dataset(
            n_screams=2,
            n_non_screams=2,
            sample_rate=self.config.audio.sample_rate,
            duration_sec=self.config.audio.duration_sec,
            seed=7,
        )
        scream_wf = next(s.waveform for s in demo_samples if s.label == 1)
        nonscream_wf = next(s.waveform for s in demo_samples if s.label == 0)

        stages = self.preprocessor.process_with_stages(scream_wf)
        scream_mel = compute_mel_spectrogram(stages["final"], sample_rate=self.config.audio.sample_rate)
        nonscream_mel = compute_mel_spectrogram(
            self.preprocessor.process(nonscream_wf), sample_rate=self.config.audio.sample_rate
        )
        snr_levels, svm_acc, mlp_acc = self.benchmark_snr_robustness(bundle)

        gen = ChartSuiteGenerator(self.config.paths.charts_dir)
        paths = gen.generate_all(
            reports=bundle.reports,
            xai_importances=bundle.xai_importances,
            sample_rate=self.config.audio.sample_rate,
            raw_wave=stages["raw"],
            bandpass_wave=stages["bandpass"],
            denoised_wave=stages["denoised"],
            scream_mel=scream_mel,
            nonscream_mel=nonscream_mel,
            snr_levels=snr_levels,
            svm_snr_acc=svm_acc,
            mlp_snr_acc=mlp_acc,
        )
        self.logger.info("Generated %d charts in %s", len(paths), self.config.paths.charts_dir)
        return paths

    def load_predictor(self, model_name: Optional[str] = None) -> ScreamPredictor:
        """Load trained classifier from models/saved/."""
        name = model_name or self.config.model.primary_model
        model_path = self.config.paths.models_dir / f"{name}_model.joblib"
        if not model_path.exists():
            model_path = self.config.paths.models_dir / "best_model.joblib"
        return ScreamPredictor.from_file(
            model_path=model_path,
            preprocess_fn=self.preprocessor.process,
            extract_fn=self.extractor.extract,
            feature_names=self.extractor.get_feature_names(),
            threshold=self.config.model.scream_probability_threshold,
            model_name=name,
        )

    def trigger_sos_response(self, confidence: float, simulate_camera: bool = False) -> Dict[str, Any]:
        """Execute automated 5s video capture and send SOS alert email."""
        self.location.zone = classify_zone(scream_count_recent=1, confidence=confidence)
        artifact = self.recorder.capture_evidence(
            location=self.location.short_name,
            zone=self.location.zone,
            confidence=confidence,
            simulate_only=simulate_camera,
        )
        record = self.notifier.send_alert(
            recipients=self.config.alert.recipient_emails,
            timestamp=local_timestamp_str(),
            location=self.location,
            confidence=confidence,
            video_path=artifact.video_path,
            video_duration_sec=self.config.alert.video_duration_sec,
        )
        return {"evidence": artifact, "alert": record}

    def analyze_wav(self, wav_path: Path) -> Any:
        """Load and classify a WAV file."""
        predictor = self.load_predictor()
        audio, _ = load_wav(wav_path, target_sr=self.config.audio.sample_rate)
        return predictor.predict_waveform(audio)
