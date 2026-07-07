"""Feature extraction for classical DAS machine learning."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal, stats

from .signal_processing import spatial_coherence, supported_band


def bandpower(window: np.ndarray, fs: float, low: float, high: float) -> float:
    band = supported_band(low, high, fs)
    if band is None:
        return np.nan
    freqs, psd = signal.welch(window, fs=fs, axis=0, nperseg=min(256, window.shape[0]))
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(mask):
        return np.nan
    return float(np.nanmean(np.trapezoid(psd[mask], freqs[mask], axis=0)))


def spectral_entropy(window: np.ndarray, fs: float) -> float:
    freqs, psd = signal.welch(window, fs=fs, axis=0, nperseg=min(256, window.shape[0]))
    power = np.nanmean(psd, axis=1)
    prob = power / (np.sum(power) + 1e-12)
    return float(-np.sum(prob * np.log2(prob + 1e-12)) / np.log2(len(prob)))


def spectral_centroid(window: np.ndarray, fs: float) -> float:
    freqs, psd = signal.welch(window, fs=fs, axis=0, nperseg=min(256, window.shape[0]))
    power = np.nanmean(psd, axis=1)
    return float(np.sum(freqs * power) / (np.sum(power) + 1e-12))


def dominant_frequency(window: np.ndarray, fs: float) -> float:
    freqs, psd = signal.welch(window, fs=fs, axis=0, nperseg=min(256, window.shape[0]))
    power = np.nanmean(psd, axis=1)
    return float(freqs[int(np.argmax(power))])


def extract_window_features(window: np.ndarray, fs: float) -> dict[str, float]:
    arr = np.asarray(window, dtype=float)
    flattened = arr.reshape(-1)
    zc = np.mean(np.diff(np.signbit(arr), axis=0))
    return {
        "rms": float(np.sqrt(np.nanmean(arr**2))),
        "variance": float(np.nanvar(arr)),
        "kurtosis": float(stats.kurtosis(flattened, fisher=True, nan_policy="omit")),
        "skewness": float(stats.skew(flattened, nan_policy="omit")),
        "zero_crossing_rate": float(zc),
        "bandpower_0p1_5": bandpower(arr, fs, 0.1, 5.0),
        "bandpower_1_20": bandpower(arr, fs, 1.0, 20.0),
        "bandpower_10_100": bandpower(arr, fs, 10.0, 100.0),
        "spectral_centroid": spectral_centroid(arr, fs),
        "spectral_entropy": spectral_entropy(arr, fs),
        "dominant_frequency": dominant_frequency(arr, fs),
        "channel_correlation": channel_correlation(arr),
        "adjacent_spatial_coherence": spatial_coherence(arr),
    }


def channel_correlation(window: np.ndarray) -> float:
    arr = np.asarray(window)
    if arr.shape[1] < 2:
        return 0.0
    sub = arr[:, np.linspace(0, arr.shape[1] - 1, min(arr.shape[1], 16), dtype=int)]
    corr = np.corrcoef(sub.T)
    upper = corr[np.triu_indices_from(corr, k=1)]
    return float(np.nanmean(upper)) if upper.size else 0.0


def extract_feature_table(windows: np.ndarray, fs: float, labels: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for idx, window in enumerate(windows):
        row = extract_window_features(window, fs)
        row["window_id"] = idx
        if labels is not None:
            row["label"] = str(labels[idx])
        rows.append(row)
    df = pd.DataFrame(rows)
    numeric = df.select_dtypes(include=[np.number]).columns
    df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df
