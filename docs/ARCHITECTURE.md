# System Architecture & Dataflow

## End-to-End Pipeline

1. **Audio Capture & Preprocessing** (`src/preprocessing/`)
   - Bandpass Filtering (noise reduction)
   - Spectral Subtraction / Adaptive Noise Reduction
   - Amplitude Normalization
   - Energy-based Silence Removal
   - Audio Data Augmentation

2. **Feature Extraction** (`src/features/`)
   - MFCC (Mel-Frequency Cepstral Coefficients + delta/delta-delta)
   - Spectral Centroid & Spectral Roll-off
   - Chroma Features (harmonic pitch class)
   - Discrete Wavelet Transform (DWT time-frequency features)
   - STFT / Mel-Spectrogram

3. **Classification & Explainability** (`src/models/`)
   - Support Vector Machine (SVM)
   - Multilayer Perceptron (MLP)
   - Random Forest (RF) & K-Nearest Neighbors (KNN) baselines
   - Hybrid Spectrogram-ML Classifier
   - Explainable AI (XAI) Feature Attribution

4. **Verification State Machine** (`src/verification/`)
   - Scream Detected -> Ask Encoded Secret Question
   - Correct Answer -> Ignore & Resume Background Monitoring
   - Incorrect / Timeout -> Trigger SOS Alert & Video Forensics

5. **Automated Video Forensics** (`src/forensics/`)
   - OpenCV `VideoCapture` 5-second evidence clip recording
   - Forensic HUD overlay (timestamp, location, confidence, zone)

6. **Alerting & Geolocation** (`src/alerts/`)
   - Zone classification (`SAFE ZONE`, `WARNING ZONE`, `DANGER ZONE`)
   - Google Maps link generation
   - Email alert with 5-second video evidence attached

7. **Dashboard & Analytics** (`src/ui/`, `src/analytics/`)
   - Audio Recognition Dashboard (`Start Recognition`, `Stop Recognition`, `Open in Google Maps`, `Logout`)
   - Monthly metrics, Table II benchmarks, confusion matrices, ROC/PR curves, acoustic plots, XAI & SNR charts
