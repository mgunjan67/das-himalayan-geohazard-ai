"""Preprocessing operations for DAS matrices."""

from __future__ import annotations

import numpy as np
from scipy import signal


def demean(data: np.ndarray, axis: int = 0) -> np.ndarray:
    return np.asarray(data) - np.nanmean(data, axis=axis, keepdims=True)


def detrend(data: np.ndarray, axis: int = 0, kind: str = "linear") -> np.ndarray:
    return signal.detrend(np.asarray(data), axis=axis, type=kind)


def robust_zscore(data: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(data)
    median = np.nanmedian(arr, axis=axis, keepdims=True)
    mad = np.nanmedian(np.abs(arr - median), axis=axis, keepdims=True)
    return (arr - median) / (1.4826 * mad + eps)


def standardize(data: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(data)
    return (arr - np.nanmean(arr, axis=axis, keepdims=True)) / (np.nanstd(arr, axis=axis, keepdims=True) + eps)


def decimate_if_needed(data: np.ndarray, fs: float, target_fs: float | None = None) -> tuple[np.ndarray, float]:
    if target_fs is None or fs <= target_fs:
        return data, fs
    factor = max(1, int(round(fs / target_fs)))
    return signal.decimate(data, factor, axis=0, zero_phase=True), fs / factor


def replace_nonfinite(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if np.isfinite(arr).all():
        return arr
    finite = arr[np.isfinite(arr)]
    fill = float(np.median(finite)) if finite.size else 0.0
    return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)
