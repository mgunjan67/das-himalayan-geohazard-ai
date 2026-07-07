import numpy as np

from das_geohazard.windows import make_windows


def test_window_count():
    data = np.zeros((100, 4))
    labels = np.array(["background"] * 100)
    out = make_windows(data, fs=10, window_seconds=2, overlap=0.5, labels=labels)
    assert out.windows.shape == (9, 20, 4)
    assert len(out.starts) == 9
    assert len(out.labels) == 9
