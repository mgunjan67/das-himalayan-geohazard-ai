"""Minimal PyTorch training utilities for DAS windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .models_dl import DAS1DCNN, detect_device


class DASWindowDataset(Dataset):
    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        self.windows = windows.astype("float32")
        self.labels = labels.astype("int64")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.windows[idx]), torch.tensor(self.labels[idx])


@dataclass
class DLTrainingResult:
    model: nn.Module
    history: list[dict[str, float]]


def train_small_cnn(windows: np.ndarray, labels: np.ndarray, epochs: int = 3, batch_size: int = 16, lr: float = 1e-3) -> DLTrainingResult:
    device = detect_device()
    n_classes = int(np.max(labels)) + 1
    model = DAS1DCNN(n_channels=windows.shape[2], n_classes=n_classes).to(device)
    loader = DataLoader(DASWindowDataset(windows, labels), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(xb)
            correct += int((logits.argmax(1) == yb).sum().item())
            total += len(xb)
        history.append({"epoch": epoch + 1, "loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)})
    return DLTrainingResult(model=model, history=history)
