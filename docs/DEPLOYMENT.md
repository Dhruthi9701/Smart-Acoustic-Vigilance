# Edge & Desktop Deployment Guide

## Requirements

- Python 3.10+
- Core dependencies: `numpy`, `scipy`, `scikit-learn`, `opencv-python`, `matplotlib`, `seaborn`, `pandas`, `joblib`, `sounddevice`

## Running on Desktop

```bash
git checkout develop
pip install -r requirements.txt
python run.py --train --charts
python run.py --dashboard
```

## Edge Deployment Notes (Raspberry Pi / Smart Hubs)

- Use `svm` or `knn` as `primary_model` in `ModelConfig` for sub-millisecond inference latency.
- Set `allow_synthetic_fallback=True` in `ForensicCameraRecorder` if running headless without a CSI/USB camera.
- Configure SMTP credentials via `SystemConfig.load_json()` for live email evidence delivery.
