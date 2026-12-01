"""Unit tests for WAV I/O and security hashing utilities."""

import numpy as np

from src.utils import hash_secret, load_wav, pad_or_truncate, save_wav, verify_secret


def test_wav_roundtrip_and_padding(tmp_path):
    t = np.linspace(0, 0.5, 11025, endpoint=False)
    sig = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    wav_path = tmp_path / "tone.wav"
    save_wav(wav_path, sig, sample_rate=22050)
    loaded, sr = load_wav(wav_path, target_sr=22050)
    assert sr == 22050
    assert len(loaded) == len(sig)
    assert len(pad_or_truncate(loaded, 22050)) == 22050


def test_secret_hashing_and_verification():
    h = hash_secret("MySecret123")
    assert verify_secret("mysecret123", h) is True
    assert verify_secret("wrong", h) is False
