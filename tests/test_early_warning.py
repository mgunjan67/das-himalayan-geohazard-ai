import numpy as np

from das_geohazard.early_warning import DASEarlyWarningSystem


class DummyModel:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, row):
        return np.array([[1 - self.p, self.p]])


class DummyEncoder:
    classes_ = np.array(["background", "landslide_precursor"])


def test_persistent_high_risk_generates_alert(tmp_path):
    system = DASEarlyWarningSystem(
        model=DummyModel(0.9),
        label_encoder=DummyEncoder(),
        feature_columns=["rms"],
        persistence_windows=3,
        cooldown_seconds=0,
        alert_log_path=tmp_path / "alerts.jsonl",
    )
    window = np.random.randn(100, 8)
    assert system.update(window, fs=50, timestamp=0) is None
    assert system.update(window, fs=50, timestamp=1) is None
    alert = system.update(window, fs=50, timestamp=2)
    assert alert is not None
    assert alert.hazard == "landslide_precursor"


def test_single_spike_no_alert(tmp_path):
    system = DASEarlyWarningSystem(
        model=DummyModel(0.9),
        label_encoder=DummyEncoder(),
        feature_columns=["rms"],
        persistence_windows=3,
        cooldown_seconds=0,
        alert_log_path=tmp_path / "alerts.jsonl",
    )
    alert = system.update(np.random.randn(100, 8), fs=50, timestamp=0)
    assert alert is None
