"""Reproducible 5-fold Stratified CV benchmark across all 8 models on 255 real WAVs."""

import csv
import json
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SystemConfig
from src.features import AcousticFeatureExtractor
from src.models import ScreamClassifierFactory, load_wav_dataset
from src.models.deep_cnn import SpectrogramCNNClassifier
from src.preprocessing import AudioPreprocessor, augment_waveform


def main() -> None:
    cfg = SystemConfig()
    cfg.paths.ensure_all()
    prep = AudioPreprocessor(
        sample_rate=cfg.audio.sample_rate,
        target_duration_sec=cfg.audio.duration_sec,
        low_hz=cfg.audio.bandpass_low_hz,
        high_hz=cfg.audio.bandpass_high_hz,
        use_spectral_subtraction=cfg.audio.enable_spectral_subtraction,
        silence_top_db=cfg.audio.silence_threshold_db,
    )
    ext = AcousticFeatureExtractor(sample_rate=cfg.audio.sample_rate)

    # Load manifest to preserve category metadata for hard-negative error analysis
    manifest_path = cfg.paths.data_dir / "dataset_manifest.csv"
    cat_map = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                cat_map[row["filename"]] = row["category"]

    # Load all real WAVs with filename order matching load_wav_dataset
    raw_samples = []
    for folder, label in (("scream", 1), ("non_scream", 0)):
        sub = cfg.paths.samples_dir / folder
        for wav_p in sorted(sub.glob("*.wav")):
            from src.utils import load_wav
            wf, _ = load_wav(wav_p, target_sr=cfg.audio.sample_rate)
            raw_samples.append((wav_p.name, wf, label, cat_map.get(wav_p.name, folder)))

    n_total = len(raw_samples)
    n_pos = sum(1 for r in raw_samples if r[2] == 1)
    n_neg = n_total - n_pos
    print(f"Benchmarking on {n_total} REAL WAVs ({n_pos} scream, {n_neg} non_scream)...")

    preprocessed_waves = [prep.process(r[1]) for r in raw_samples]
    X = np.vstack([ext.extract(pw) for pw in preprocessed_waves]).astype(np.float32)
    y = np.array([r[2] for r in raw_samples], dtype=np.int64)
    categories = [r[3] for r in raw_samples]

    classical_names = list(cfg.model.supported_models)
    all_names = classical_names + ["spectrogram_cnn"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_metrics = {m: [] for m in all_names}
    oof_preds = {m: np.zeros(n_total, dtype=np.int64) for m in all_names}
    oof_probs = {m: np.zeros(n_total, dtype=np.float64) for m in all_names}

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        # Train-fold-only minority augmentation (no leakage)
        aug_X_list = [X[tr_idx]]
        aug_y_list = [y[tr_idx]]
        aug_waves_cnn = [preprocessed_waves[i] for i in tr_idx]
        aug_y_cnn = [int(y[i]) for i in tr_idx]

        extra_feats = []
        extra_labels = []
        for idx in tr_idx:
            if y[idx] == 1:
                for aug_wf in augment_waveform(raw_samples[idx][1], seed=42 + fold_idx * 100 + idx)[:2]:
                    pw = prep.process(aug_wf)
                    extra_feats.append(ext.extract(pw))
                    extra_labels.append(1)
                    aug_waves_cnn.append(pw)
                    aug_y_cnn.append(1)
        if extra_feats:
            aug_X_list.append(np.vstack(extra_feats))
            aug_y_list.append(np.array(extra_labels, dtype=np.int64))

        X_tr = np.vstack(aug_X_list)
        y_tr = np.concatenate(aug_y_list)
        X_va = X[va_idx]
        y_va = y[va_idx]

        for name in classical_names:
            clf = ScreamClassifierFactory.create(name, random_state=42)
            clf.fit(X_tr, y_tr)
            yp = clf.predict(X_va)
            yprob = clf.predict_proba(X_va)[:, 1]
            oof_preds[name][va_idx] = yp
            oof_probs[name][va_idx] = yprob
            cm = confusion_matrix(y_va, yp, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            fold_metrics[name].append({
                "acc": accuracy_score(y_va, yp) * 100.0,
                "prec": precision_score(y_va, yp, zero_division=0) * 100.0,
                "rec": recall_score(y_va, yp, zero_division=0) * 100.0,
                "f1": f1_score(y_va, yp, zero_division=0) * 100.0,
                "auc": roc_auc_score(y_va, yprob),
                "fpr": (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0,
            })

        # PyTorch 2D SpectrogramCNN
        cnn = SpectrogramCNNClassifier(sample_rate=cfg.audio.sample_rate, epochs=25, random_state=42 + fold_idx)
        cnn.fit(aug_waves_cnn, np.array(aug_y_cnn, dtype=np.int64))
        va_waves = [preprocessed_waves[i] for i in va_idx]
        yprob_cnn = cnn.predict_proba(va_waves)[:, 1]
        yp_cnn = (yprob_cnn >= 0.5).astype(np.int64)
        oof_preds["spectrogram_cnn"][va_idx] = yp_cnn
        oof_probs["spectrogram_cnn"][va_idx] = yprob_cnn
        cm = confusion_matrix(y_va, yp_cnn, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fold_metrics["spectrogram_cnn"].append({
            "acc": accuracy_score(y_va, yp_cnn) * 100.0,
            "prec": precision_score(y_va, yp_cnn, zero_division=0) * 100.0,
            "rec": recall_score(y_va, yp_cnn, zero_division=0) * 100.0,
            "f1": f1_score(y_va, yp_cnn, zero_division=0) * 100.0,
            "auc": roc_auc_score(y_va, yprob_cnn),
            "fpr": (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0,
        })

    # Measure inference latency & serialized model size on full dataset
    summary_rows = []
    tmp_model_dir = cfg.paths.models_dir
    tmp_model_dir.mkdir(parents=True, exist_ok=True)

    for name in all_names:
        fm = fold_metrics[name]
        if name == "spectrogram_cnn":
            full_cnn = SpectrogramCNNClassifier(sample_rate=cfg.audio.sample_rate, epochs=25, random_state=42)
            full_cnn.fit(preprocessed_waves, y)
            t0 = time.perf_counter()
            for _ in range(25):
                full_cnn.predict_proba([preprocessed_waves[0]])
            lat_ms = ((time.perf_counter() - t0) / 25.0) * 1000.0
            m_path = tmp_model_dir / "spectrogram_cnn.pt"
            torch.save(full_cnn.net.state_dict(), m_path)
            size_kb = m_path.stat().st_size / 1024.0
        else:
            clf = ScreamClassifierFactory.create(name, random_state=42)
            clf.fit(X, y)
            sample_vec = X[0:1]
            t0 = time.perf_counter()
            for _ in range(100):
                clf.predict_proba(sample_vec)
            lat_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
            m_path = tmp_model_dir / f"{name}_ms.joblib"
            joblib.dump(clf, m_path)
            size_kb = m_path.stat().st_size / 1024.0

        row = {
            "model": name,
            "acc_mean": round(float(np.mean([f["acc"] for f in fm])), 2),
            "acc_std": round(float(np.std([f["acc"] for f in fm])), 2),
            "prec_mean": round(float(np.mean([f["prec"] for f in fm])), 2),
            "rec_mean": round(float(np.mean([f["rec"] for f in fm])), 2),
            "f1_mean": round(float(np.mean([f["f1"] for f in fm])), 2),
            "f1_std": round(float(np.std([f["f1"] for f in fm])), 2),
            "auc_mean": round(float(np.mean([f["auc"] for f in fm])), 4),
            "fpr_mean": round(float(np.mean([f["fpr"] for f in fm])), 2),
            "latency_ms": round(lat_ms, 3),
            "size_kb": round(size_kb, 1),
        }
        summary_rows.append(row)
        print(
            f"{name:18s} | Acc={row['acc_mean']:5.2f}±{row['acc_std']:4.2f}% | "
            f"Prec={row['prec_mean']:5.2f}% | Rec={row['rec_mean']:5.2f}% | "
            f"F1={row['f1_mean']:5.2f}±{row['f1_std']:4.2f}% | AUC={row['auc_mean']:.3f} | "
            f"FPR={row['fpr_mean']:5.2f}% | Lat={row['latency_ms']:6.3f}ms | Size={row['size_kb']:7.1f}KB"
        )

    # Hard-negative error analysis by category for best classical & CNN models
    best_model = max(summary_rows, key=lambda r: r["f1_mean"])["model"]
    best_preds = oof_preds[best_model]
    cat_errors = {}
    for cat in sorted(set(categories)):
        idxs = [i for i, c in enumerate(categories) if c == cat]
        if not idxs:
            continue
        err_rate = float(np.mean([best_preds[i] != y[i] for i in idxs]) * 100.0)
        cat_errors[cat] = {"count": len(idxs), "error_rate_pct": round(err_rate, 2)}

    df = pd.DataFrame(summary_rows)
    df.to_csv(cfg.paths.reports_dir / "ms_benchmark_table.csv", index=False)
    payload = {
        "dataset": {"total": n_total, "scream": n_pos, "non_scream": n_neg},
        "best_model": best_model,
        "models": summary_rows,
        "category_error_analysis": cat_errors,
    }
    (cfg.paths.reports_dir / "ms_benchmark_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"\nSaved benchmark table & JSON to {cfg.paths.reports_dir}")
    print("Category error analysis for", best_model, ":", cat_errors)


if __name__ == "__main__":
    main()
