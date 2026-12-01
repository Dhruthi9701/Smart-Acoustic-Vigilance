# Evaluation Results & Visual Charts

## Paper Reference Benchmark (Table II)

| Metric | Paper Value | Description |
| --- | --- | --- |
| Accuracy | 86.5% | Overall proportion of correctly classified audio samples |
| Precision | 80.2% | Proportion of predicted screams that are true screams |
| Recall (Sensitivity) | 88.7% | Proportion of actual screams correctly identified |
| F1-Score | 89.4% | Balanced harmonic mean of precision and recall |
| False Positive Rate | 5.6% | Non-scream sounds incorrectly classified as screams |

## Generated Result Charts (`reports/charts/`)

1. `fig1_monthly_metrics.png` — Monthly SOS Activations, Avg Response Time (s), and False Positives (`2023-01` to `2025-01`).
2. `table2_paper_metrics.png` — Visual bar chart of Table II performance metrics.
3. `model_comparison.png` — Multi-model benchmark comparing SVM, MLP, Random Forest, KNN, and Hybrid CNN-SVM.
4. `confusion_matrices.png` — Side-by-side confusion matrix heatmaps across classifiers.
5. `roc_and_pr_curves.png` — ROC (with AUC) and Precision-Recall curves.
6. `xai_feature_importance.png` — Explainable AI (XAI) top acoustic feature contributions.
7. `preprocessing_stages.png` — Raw vs Butterworth Bandpass vs Spectral Subtraction waveforms.
8. `spectrogram_comparison.png` — Scream vs Non-Scream Mel-Spectrograms.
9. `snr_noise_robustness.png` — Accuracy degradation across 30 dB to 0 dB SNR noise conditions.
