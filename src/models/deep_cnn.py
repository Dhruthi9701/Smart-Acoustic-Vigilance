"""PyTorch 2D Mel-Spectrogram CNN baseline for scream vs non-scream classification."""

from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.spectrogram import compute_mel_spectrogram


class _SpectrogramNet(nn.Module):
    """Compact 3-block 2D CNN over log-Mel spectrograms."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class SpectrogramCNNClassifier:
    """Scikit-learn-compatible PyTorch 2D CNN trained on log-Mel spectrograms."""

    def __init__(
        self,
        sample_rate: int = 22050,
        n_mels: int = 64,
        epochs: int = 25,
        batch_size: int = 16,
        lr: float = 1e-3,
        random_state: int = 42,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.device = torch.device("cpu")
        self.net = _SpectrogramNet().to(self.device)
        self._mean = 0.0
        self._std = 1.0

    def _to_mel_tensor(self, waveforms: List[np.ndarray]) -> torch.Tensor:
        specs = []
        for wf in waveforms:
            mel = compute_mel_spectrogram(wf, sample_rate=self.sample_rate, n_mels=self.n_mels)
            specs.append(mel)
        arr = np.stack(specs, axis=0)[:, None, :, :].astype(np.float32)
        return torch.from_numpy(arr)

    def fit(self, waveforms: List[np.ndarray], y: np.ndarray) -> "SpectrogramCNNClassifier":
        """Train the 2D CNN on preprocessed waveforms and binary labels."""
        torch.manual_seed(self.random_state)
        self.net = _SpectrogramNet().to(self.device)

        X_t = self._to_mel_tensor(waveforms)
        self._mean = float(X_t.mean().item())
        self._std = float(X_t.std().item()) + 1e-6
        X_t = (X_t - self._mean) / self._std
        y_t = torch.from_numpy(y.astype(np.int64))

        n_pos = max(1, int(np.sum(y == 1)))
        n_neg = max(1, int(np.sum(y == 0)))
        weights = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32, device=self.device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)

        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True)
        self.net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                out = self.net(bx.to(self.device))
                loss = criterion(out, by.to(self.device))
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, waveforms: List[np.ndarray]) -> np.ndarray:
        """Return class probabilities [P(non_scream), P(scream)] for each waveform."""
        self.net.eval()
        X_t = (self._to_mel_tensor(waveforms) - self._mean) / self._std
        with torch.no_grad():
            logits = self.net(X_t.to(self.device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict(self, waveforms: List[np.ndarray]) -> np.ndarray:
        """Return binary predictions (0/1)."""
        return np.argmax(self.predict_proba(waveforms), axis=1)

    def parameter_count(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)
