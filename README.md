# Smart Acoustic Vigilance

**An AI-Driven Scream Detection and Alerting System with Automated Video Forensics**

Based on the IEEE research paper:
> *Smart Acoustic Vigilance : An AI-Driven Scream Detection and Alerting System with Automated Video Forensics*  
> Sahana B, S Mayur, Saniha Manjunath, Shreya K, Thejaswini Adoor — Dept. of CSE, RNS Institute of Technology, Bengaluru, India.

---

## Branching Strategy

- **`main`**: Contains **only the repository code structure** and documentation.
- **`develop`**: Integrated full-system branch containing all merged feature branches.
- **`feature/*`**: Individual feature branches:
  - `feature/config-and-utils`
  - `feature/audio-preprocessing`
  - `feature/feature-extraction`
  - `feature/ml-models`
  - `feature/verification-flow`
  - `feature/camera-forensics`
  - `feature/alert-system`
  - `feature/dashboard-ui`
  - `feature/analytics-charts`
  - `feature/tests-and-cli`

---

## Project Structure

```text
Smart-Acoustic-Vigilance/
├── src/
│   ├── config/          # System settings, paths, zone & alert configuration
│   ├── utils/           # Logging, audio I/O, hashing, helpers
│   ├── preprocessing/   # Bandpass filter, spectral subtraction, normalization, silence removal, augmentation
│   ├── features/        # MFCC, Spectral Centroid, Spectral Roll-off, Chroma, Wavelet (DWT), Spectrogram
│   ├── models/          # Dataset generator/loader, SVM, MLP, RF, KNN, Hybrid CNN-SVM, XAI & evaluation
│   ├── verification/    # Secret question verification state machine
│   ├── forensics/       # OpenCV 5-second automated video capture & forensic HUD overlay
│   ├── alerts/          # Geolocation, Google Maps links, SMTP email evidence delivery & audit log
│   ├── ui/              # Audio Recognition Dashboard (Tkinter GUI)
│   └── analytics/       # Publication-ready result charts & metrics visualizations
├── tests/               # Unit and integration test suite
├── docs/                # Architecture and dataflow documentation
├── data/                # Raw/augmented audio samples
├── models/saved/        # Trained model artifacts
├── evidence/            # Captured 5-second forensic video clips
├── reports/charts/      # Generated result charts (PNG)
├── run.py               # Main CLI entrypoint
└── requirements.txt
```

---

## Quick Start (on `develop` branch)

```bash
git checkout develop
pip install -r requirements.txt
python run.py --train --charts
python run.py --dashboard
pytest -v
```
