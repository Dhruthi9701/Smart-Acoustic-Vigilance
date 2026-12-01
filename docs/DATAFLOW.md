# Scream Detection & Verification Dataflow

1. **Continuous Listening**: `AudioRecognitionDashboard` captures audio windows (`22050 Hz`, `3.0 s`).
2. **Preprocessing**: Bandpass filter (`300-4000 Hz`) -> Spectral Subtraction -> Peak Normalization -> Silence Removal.
3. **Feature Extraction**: 20 MFCCs + Deltas + Spectral Centroid/Roll-off/Bandwidth/ZCR + 12 Chroma + 4-level DWT.
4. **Classification**: SVM / MLP / RF / KNN / Hybrid CNN-SVM predicts `Scream` or `Non-Scream`.
5. **Secret Question Verification**:
   - If `Non-Scream`: Continue Monitoring.
   - If `Scream`: Prompt encoded Secret Question.
   - If Answer Correct: `No Alert` -> Resume Monitoring.
   - If Incorrect or Timeout: Trigger **Alert System**.
6. **Automated Video Forensics & SOS**:
   - OpenCV records a **5-second** `.mp4` clip with forensic HUD overlay.
   - Email alert (`Scream Detected - Evidence Attached`) with Google Maps link and video attachment is dispatched or queued to offline outbox.
