"""Benchmark inference latency and accuracy across all supported classifiers."""

from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline_runner import SmartAcousticVigilanceApp


def main() -> None:
    app = SmartAcousticVigilanceApp()
    bundle = app.train_models(n_per_class=60)
    sample = np.zeros(app.config.audio.num_samples, dtype=np.float32)
    feats = app.extractor.extract(app.preprocessor.process(sample)).reshape(1, -1)

    for name, clf in bundle.models.items():
        t0 = time.perf_counter()
        for _ in range(100):
            clf.predict(feats)
        ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
        rep = bundle.reports[name]
        print(f"{name:14s} | Acc={rep.accuracy*100:6.2f}% | F1={rep.f1_score*100:6.2f}% | Latency={ms:6.3f} ms/sample")


if __name__ == "__main__":
    main()
