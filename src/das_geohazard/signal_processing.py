"""Signal-processing routines for DAS event analysis."""

from __future__ import annotations

import numpy as np
from scipy import signal


def supported_band(low: float, high: float, fs: float) -> tuple[float, float] | None:
    nyquist = fs / 2.0
    if low <= 0:
        low = max(1e-6, low)
    if low >= nyquist:
        return None
    high = min(high, nyquist * 0.95)
    if high <= low:
        return None
    return low, high


def bandpass(data: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    band = supported_band(low, high, fs)
    if band is None:
        raise ValueError(f"Band {low}-{high} Hz is not supported by sampling rate {fs} Hz.")
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, data, axis=0)


def notch_filter(data: np.ndarray, fs: float, frequency: float, quality_factor: float = 30.0) -> np.ndarray:
    if frequency >= fs / 2:
        return data
    b, a = signal.iirnotch(frequency, quality_factor, fs=fs)
    return signal.filtfilt(b, a, data, axis=0)


def welch_psd(data: np.ndarray, fs: float, nperseg: int = 512, noverlap: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    return signal.welch(data, fs=fs, axis=0, nperseg=min(nperseg, data.shape[0]), noverlap=noverlap)


def spectrogram(data: np.ndarray, fs: float, channel: int = 0, nperseg: int = 256, noverlap: int = 192):
    channel = int(np.clip(channel, 0, data.shape[1] - 1))
    return signal.spectrogram(data[:, channel], fs=fs, nperseg=min(nperseg, data.shape[0]), noverlap=min(noverlap, max(0, min(nperseg, data.shape[0]) - 1)))


def sta_lta(data: np.ndarray, fs: float, sta_seconds: float = 0.5, lta_seconds: float = 5.0) -> np.ndarray:
    energy = np.nanmean(np.asarray(data) ** 2, axis=1)
    sta_n = max(1, int(sta_seconds * fs))
    lta_n = max(sta_n + 1, int(lta_seconds * fs))
    sta = np.convolve(energy, np.ones(sta_n) / sta_n, mode="same")
    lta = np.convolve(energy, np.ones(lta_n) / lta_n, mode="same")
    return sta / (lta + 1e-12)


def trigger_intervals(characteristic: np.ndarray, on: float = 3.0, off: float = 1.5) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    active = False
    start = 0
    for idx, value in enumerate(characteristic):
        if not active and value >= on:
            active = True
            start = idx
        elif active and value <= off:
            intervals.append((start, idx))
            active = False
    if active:
        intervals.append((start, len(characteristic) - 1))
    return intervals


def spatial_coherence(data: np.ndarray) -> float:
    arr = np.asarray(data)
    if arr.shape[1] < 2:
        return 0.0
    left = arr[:, :-1].reshape(-1)
    right = arr[:, 1:].reshape(-1)
    if np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])
