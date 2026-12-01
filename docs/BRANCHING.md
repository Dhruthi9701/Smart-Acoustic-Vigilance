# Git Branching & Integration Guide

- `main`: Contains **only** the project directory structure, `README.md`, `requirements.txt`, `.gitignore`, `docs/ARCHITECTURE.md`, and package `__init__.py` skeletons.
- `feature/config-and-utils`: Configuration dataclasses and logging/audio/security utilities.
- `feature/audio-preprocessing`: Bandpass filtering, spectral subtraction, normalization, silence removal, and augmentation.
- `feature/feature-extraction`: MFCC, spectral, chroma, wavelet (DWT), and Mel-spectrogram extractors.
- `feature/ml-models`: Dataset generator/loader, SVM, MLP, RF, KNN, Hybrid CNN-SVM, evaluator, and XAI.
- `feature/verification-flow`: Secret question manager and verification state machine.
- `feature/camera-forensics`: OpenCV 5-second video forensics recorder and HUD overlay.
- `feature/alert-system`: Geolocation, zone classifier, Google Maps URL builder, and email notifier.
- `feature/dashboard-ui`: Tkinter Audio Recognition Dashboard and verification modal.
- `feature/analytics-charts`: All 9 publication-ready result and diagnostic charts.
- `feature/tests-and-cli`: End-to-end `SmartAcousticVigilanceApp`, `run.py` CLI, scripts, and integration tests.
- `develop`: Integrated branch containing all merged features, ready to run.
