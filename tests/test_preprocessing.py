import numpy as np

from das_geohazard.preprocessing import demean, detrend, robust_zscore
from das_geohazard.signal_processing import bandpass


def test_preprocessing_shape_and_filter():
    data = np.random.randn(1000, 8)
    assert demean(data).shape == data.shape
    assert detrend(data).shape == data.shape
    assert robust_zscore(data).shape == data.shape
    filtered = bandpass(data, fs=100, low=1, high=10)
    assert filtered.shape == data.shape
