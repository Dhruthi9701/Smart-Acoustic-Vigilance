# Smart Acoustic Vigilance: Edge-Efficient Human Scream Detection with Automated Video Forensics

## Abstract
Urban safety and emergency response systems require low-latency, privacy-preserving acoustic event detection capable of operating on resource-constrained edge hardware. We present **Smart Acoustic Vigilance**, an end-to-end distress detection and automated video forensics system evaluated on a reproducible benchmark of **N = 255 real-world audio recordings** (`92` human screams, `163` environmental and vocal non-screams) aggregated from **DynamicSuperb**, **ESC-50**, and **Freesound**. Using 5-fold Stratified Cross-Validation with strictly train-fold-only data augmentation, we compare seven classical and hybrid machine learning pipelines against a 2D Convolutional Neural Network (`SpectrogramCNN`) trained on log-Mel spectrograms. Our PCA-projected Hybrid RBF-SVM (`HYBRID_CNN_SVM`) achieves **91.37 ± 1.57% accuracy**, **87.03% precision**, **90.23% recall**, **88.37 ± 1.35% F1-score**, and **0.973 ROC-AUC** at **1.512 ms/sample** CPU inference latency (**103.5 KB** footprint)—outperforming the 2D CNN baseline (`83.92 ± 8.17%` accuracy, `17.747 ms/sample`) by **+7.45 percentage points** while running **11.7× faster**. We further provide category-level hard-negative error analysis, permutation feature attribution (XAI), and an automated 5-second OpenCV forensic capture and alerting pipeline.

---

## 1. Dataset & Reproducibility
All experiments are conducted on `data/dataset_manifest.csv` (**255 real `.wav` clips**, resampled to 22,050 Hz mono, active 3.0s RMS-peak windowing):
- **DynamicSuperb (`HumanScreamingDetection_Environmentdb`)**: 20 scream, 20 non-scream clips.
- **ESC-50 (GitHub)**: 72 environmental hard negatives across 9 categories (`crying_baby`, `laughing`, `siren`, `car_horn`, `engine`, `rain`, `clapping`, `coughing`, `footsteps`; 8 clips each).
- **Freesound / SCREAM (`Varun-310/SCREAM`)**: 72 real scream clips and 71 speech/laughter non-scream clips.

---

## 2. Acoustic Feature Engineering & Models
Preprocessed audio (150–7500 Hz Butterworth bandpass, peak normalization, energy-based silence trimming) is mapped to a 130+ dimensional acoustic vector:
- **Spectral & Cepstral**: 20 MFCCs (mean, std) + temporal deltas ($\Delta$), Mel-spectrogram, Spectral Centroid, Roll-off (85%), Bandwidth, Spectral Contrast (6 octave bands).
- **Noise-Resilient & Temporal**: Spectral Flatness (Wiener entropy), L2 Spectral Flux, Half-Wave Rectified Onset Strength, Zero-Crossing Rate, and autocorrelation Pitch ($F_0$).
- **Harmonic & Time-Frequency**: 12-bin Chroma STFT and 4-level Haar Discrete Wavelet Transform (DWT) sub-band energy/std.

We benchmark 7 classical/hybrid models (`SVM`, `MLP`, `RF`, `KNN`, `HYBRID_CNN_SVM`, `FAST_SVM`, `OPTIMIZED_ENSEMBLE`) against a 3-block PyTorch 2D CNN (`SpectrogramCNN`, 25 epochs, AdamW, class-weighted cross-entropy).

---

## 3. Experimental Results (5-Fold Stratified CV, N = 255)

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC | FPR (%) | Latency (ms) | Size (KB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **HYBRID_CNN_SVM** | **91.37 ± 1.57** | 87.03 | **90.23** | **88.37 ± 1.35** | 0.973 | 7.99 | 1.512 | 103.5 |
| **FAST_SVM (`SelectKBest k=48`)** | **91.37 ± 2.00** | **89.07** | 87.02 | 87.91 ± 2.77 | 0.935 | **6.16** | 1.321 | **50.8** |
| **MLP** | 90.59 ± 3.14 | 86.27 | 88.07 | 87.12 ± 4.11 | 0.963 | 8.01 | **0.585** | 449.5 |
| **SVM (RBF)** | 90.20 ± 3.28 | 85.57 | 88.13 | 86.74 ± 4.06 | 0.970 | 8.64 | 0.927 | 177.1 |
| **OPTIMIZED_ENSEMBLE** | 89.41 ± 4.40 | 83.45 | 89.18 | 86.06 ± 5.27 | **0.974** | 10.51 | 28.314 | 2987.5 |
| **Random Forest** | 88.63 ± 2.88 | 82.40 | 88.07 | 84.96 ± 3.02 | 0.953 | 11.10 | 25.642 | 965.2 |
| **KNN** | 84.71 ± 5.46 | 73.12 | 92.51 | 81.54 ± 6.17 | 0.942 | 19.70 | 4.894 | 157.2 |
| **SpectrogramCNN (PyTorch 2D)** | 83.92 ± 8.17 | 77.25 | 87.02 | 80.52 ± 6.45 | 0.958 | 17.73 | 17.747 | 109.7 |

---

## 4. Hard-Negative Error Analysis & Key Findings
Evaluating `HYBRID_CNN_SVM` out-of-fold by acoustic category (`reports/charts/error_analysis_by_category.png`):
- **0.0% error**: `clapping`, `coughing`, `engine`, `footsteps`, `laughing`, `rain`.
- **1.41% error**: `speech_or_laughter` (`n=71`).
- **9.78% error**: `scream` (`n=92`, false negatives in heavy noise).
- **12.5% – 25.0% error**: `crying_baby` (`12.5%`), `car_horn` (`25.0%`).
- **62.5% error**: `siren` (`n=8`) — emergency sirens share sustained high-pitch harmonic sweeps with human screams, identifying pitch-modulation periodicity as the primary target for future multimodal (audio + video) disambiguation.
