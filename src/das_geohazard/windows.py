"""Windowing helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WindowedDAS:
    windows: np.ndarray
    starts: np.ndarray
    labels: np.ndarray | None


def make_windows(
    data: np.ndarray,
    fs: float,
    window_seconds: float = 5.0,
    overlap: float = 0.5,
    labels: np.ndarray | None = None,
) -> WindowedDAS:
    n = int(round(window_seconds * fs))
    if n <= 0:
        raise ValueError("window_seconds and fs must produce at least one sample.")
    step = max(1, int(round(n * (1.0 - overlap))))
    if data.shape[0] < n:
        raise ValueError(f"Data length {data.shape[0]} is shorter than window length {n}.")
    starts = np.arange(0, data.shape[0] - n + 1, step, dtype=int)
    windows = np.stack([data[start : start + n] for start in starts])
    window_labels = None
    if labels is not None:
        labels_arr = np.asarray(labels)
        chosen = []
        for start in starts:
            chunk = labels_arr[start : start + n]
            values, counts = np.unique(chunk.astype(str), return_counts=True)
            chosen.append(values[int(np.argmax(counts))])
        window_labels = np.asarray(chosen)
    return WindowedDAS(windows=windows, starts=starts, labels=window_labels)
