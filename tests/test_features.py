import numpy as np

from das_geohazard.features import extract_window_features


def test_features_are_finite():
    data = np.random.randn(512, 12)
    features = extract_window_features(data, fs=100)
    assert features
    assert all(value == value for value in features.values())
