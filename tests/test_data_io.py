from pathlib import Path

from das_geohazard.data_io import guess_das_arrays, load_das
from das_geohazard.synthetic import create_synthetic_das


def test_synthetic_generation_and_loader(tmp_path: Path):
    path = create_synthetic_das(tmp_path / "synthetic.h5", samples=1024, channels=16, fs=100)
    record = load_das(path)
    assert record.data.shape == (1024, 16)
    assert record.fs == 100
    assert record.labels is not None
    assert guess_das_arrays(path)
