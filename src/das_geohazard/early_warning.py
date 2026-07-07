"""Sequential DAS early-warning prototype."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import typer

from .config import project_root
from .data_io import load_das
from .features import extract_feature_table, extract_window_features
from .synthetic import create_synthetic_das
from .utils import append_jsonl
from .windows import make_windows

demo_app = typer.Typer(help="Run the DAS early-warning demonstration.")

HAZARD_ALIASES = {
    "landslide_precursor": "landslide_precursor",
    "active_landslide": "active_landslide",
    "glacier_runoff_surge": "glacier_runoff_surge",
    "icequake_cluster": "icequake_cluster",
    "seismic_event": "seismic_event",
}


@dataclass
class RiskScore:
    timestamp: float
    hazard: str
    probability: float
    confidence: float
    uncertainty: float
    trend: str = "stable"
    features: dict[str, float] = field(default_factory=dict)
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class Alert:
    timestamp: float
    severity: str
    hazard: str
    confidence: float
    probability: float
    trend: str
    explanation: str


class DASEarlyWarningSystem:
    """Stateful sequential warning logic with persistence, hysteresis, and cooldown."""

    def __init__(
        self,
        model: Any | None = None,
        feature_columns: list[str] | None = None,
        label_encoder: Any | None = None,
        thresholds: dict[str, float] | None = None,
        persistence_windows: int = 3,
        cooldown_seconds: float = 60.0,
        minimum_confidence: float = 0.55,
        hysteresis: float = 0.10,
        allow_single_window_alerts: bool = False,
        alert_log_path: str | Path = "reports/early_warning_alerts.jsonl",
    ) -> None:
        self.model = model
        self.feature_columns = feature_columns
        self.label_encoder = label_encoder
        self.thresholds = thresholds or {
            "landslide_precursor": 0.65,
            "active_landslide": 0.65,
            "glacier_runoff_surge": 0.65,
            "icequake_cluster": 0.70,
            "seismic_event": 0.75,
        }
        self.persistence_windows = 1 if allow_single_window_alerts else max(1, persistence_windows)
        self.cooldown_seconds = cooldown_seconds
        self.minimum_confidence = minimum_confidence
        self.hysteresis = hysteresis
        self.history: list[RiskScore] = []
        self.last_alert_at: dict[str, float] = {}
        self.alerts: list[Alert] = []
        self.alert_log_path = Path(alert_log_path)
        if not self.alert_log_path.is_absolute():
            self.alert_log_path = project_root() / self.alert_log_path

    def score_window(self, window: np.ndarray, fs: float, timestamp: float | None = None) -> RiskScore:
        features = extract_window_features(window, fs)
        probabilities = self._predict_probabilities(features)
        hazard, prob = max(probabilities.items(), key=lambda kv: kv[1])
        confidence = float(prob)
        sorted_probs = sorted(probabilities.values(), reverse=True)
        uncertainty = float(1.0 - (sorted_probs[0] - sorted_probs[1])) if len(sorted_probs) > 1 else float(1.0 - prob)
        score = RiskScore(
            timestamp=time.time() if timestamp is None else timestamp,
            hazard=hazard,
            probability=float(prob),
            confidence=confidence,
            uncertainty=uncertainty,
            features=features,
            probabilities=probabilities,
        )
        score.trend = self._trend(hazard, score.probability)
        self.history.append(score)
        return score

    def update(self, window: np.ndarray, fs: float, timestamp: float | None = None) -> Alert | None:
        score = self.score_window(window, fs, timestamp=timestamp)
        if score.hazard == "background":
            return None
        if not self._persistent(score):
            return None
        now = score.timestamp
        last = self.last_alert_at.get(score.hazard, -np.inf)
        if now - last < self.cooldown_seconds:
            return None
        threshold = self.thresholds.get(score.hazard, 0.7)
        if score.probability < threshold or score.confidence < self.minimum_confidence:
            return None
        severity = self._severity(score.probability)
        explanation = (
            f"{score.hazard} probability {score.probability:.2f} persisted for "
            f"{self.persistence_windows} windows; threshold={threshold:.2f}; trend={score.trend}."
        )
        alert = Alert(
            timestamp=now,
            severity=severity,
            hazard=score.hazard,
            confidence=score.confidence,
            probability=score.probability,
            trend=score.trend,
            explanation=explanation,
        )
        self.alerts.append(alert)
        self.last_alert_at[score.hazard] = now
        append_jsonl(self.alert_log_path, asdict(alert))
        return alert

    def _predict_probabilities(self, features: dict[str, float]) -> dict[str, float]:
        if self.model is None:
            rms = features.get("rms", 0.0)
            entropy = features.get("spectral_entropy", 0.0)
            high = features.get("bandpower_10_100", 0.0)
            low = features.get("bandpower_0p1_5", 0.0)
            seismic = features.get("bandpower_1_20", 0.0)
            raw = {
                "glacier_runoff_surge": max(low, 0.0),
                "icequake_cluster": max(high * 2.0, 0.0),
                "seismic_event": max(seismic, 0.0),
                "landslide_precursor": max(rms * (1.0 - min(entropy, 1.0)), 0.0),
                "background": 0.05,
            }
            total = sum(raw.values()) + 1e-12
            return {k: float(v / total) for k, v in raw.items()}
        import pandas as pd

        columns = self.feature_columns or list(features)
        row = pd.DataFrame([{col: features.get(col, 0.0) for col in columns}])
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(row)[0]
        else:
            pred = self.model.predict(row)[0]
            probs = np.zeros(len(getattr(self.label_encoder, "classes_", [pred])))
            probs[int(pred)] = 1.0
        classes = list(getattr(self.label_encoder, "classes_", [str(i) for i in range(len(probs))]))
        model_class_ids = list(getattr(self.model, "classes_", range(len(probs))))
        aligned = {str(cls): 0.0 for cls in classes}
        for idx, class_id in enumerate(model_class_ids):
            if idx >= len(probs):
                continue
            if isinstance(class_id, (np.integer, int)) and int(class_id) < len(classes):
                aligned[str(classes[int(class_id)])] = float(probs[idx])
            else:
                aligned[str(class_id)] = float(probs[idx])
        return aligned

    def _persistent(self, score: RiskScore) -> bool:
        recent = self.history[-self.persistence_windows :]
        if len(recent) < self.persistence_windows:
            return False
        threshold = self.thresholds.get(score.hazard, 0.7) - self.hysteresis
        return all(s.hazard == score.hazard and s.probability >= threshold for s in recent)

    def _trend(self, hazard: str, current: float) -> str:
        recent = [s.probability for s in self.history[-4:] if s.hazard == hazard]
        if len(recent) < 2:
            return "stable"
        delta = current - recent[0]
        if delta > 0.05:
            return "increasing"
        if delta < -0.05:
            return "decreasing"
        return "stable"

    @staticmethod
    def _severity(probability: float) -> str:
        if probability >= 0.85:
            return "CRITICAL"
        if probability >= 0.70:
            return "WARNING"
        if probability >= 0.55:
            return "WATCH"
        return "NORMAL"

    def export_summary_csv(self, path: str | Path) -> Path:
        output = Path(path)
        if not output.is_absolute():
            output = project_root() / output
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["timestamp", "hazard", "probability", "confidence", "uncertainty", "trend"])
            writer.writeheader()
            for score in self.history:
                writer.writerow({k: getattr(score, k) for k in writer.fieldnames})
        return output


def load_warning_system(model_path: str | Path = "models/checkpoints/best_ml_model.joblib") -> DASEarlyWarningSystem:
    path = Path(model_path)
    if not path.is_absolute():
        path = project_root() / path
    if path.exists():
        payload = joblib.load(path)
        return DASEarlyWarningSystem(model=payload["model"], feature_columns=payload["feature_columns"], label_encoder=payload["label_encoder"])
    return DASEarlyWarningSystem()


def run_demo(input_path: str | Path | None = None) -> list[Alert]:
    if input_path is None:
        input_path = create_synthetic_das()
    alert_log = project_root() / "reports/early_warning_alerts.jsonl"
    if alert_log.exists():
        alert_log.unlink()
    record = load_das(input_path)
    windowed = make_windows(record.data, record.fs, window_seconds=2.0, overlap=0.5, labels=record.labels)
    system = load_warning_system()
    for idx, window in enumerate(windowed.windows):
        ts = float(record.time[windowed.starts[idx]]) if len(record.time) > windowed.starts[idx] else float(idx)
        alert = system.update(window, record.fs, timestamp=ts)
        if alert:
            print(f"{alert.severity}: {alert.hazard} p={alert.probability:.2f} {alert.explanation}")
    system.export_summary_csv("reports/metrics/risk_timeline.csv")
    _plot_risk_timeline(system.history)
    return system.alerts


def _plot_risk_timeline(history: list[RiskScore]) -> None:
    if not history:
        return
    try:
        import matplotlib.pyplot as plt

        output = project_root() / "reports/figures/risk_timeline.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        hazards = sorted({s.hazard for s in history})
        fig, ax = plt.subplots(figsize=(10, 4))
        for hazard in hazards:
            xs = [s.timestamp for s in history if s.hazard == hazard]
            ys = [s.probability for s in history if s.hazard == hazard]
            ax.plot(xs, ys, marker="o", linewidth=1, label=hazard)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Risk probability")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(output, dpi=160)
        plt.close(fig)
    except Exception as exc:
        try:
            from PIL import Image, ImageDraw

            output = project_root() / "reports/figures/risk_timeline.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            width, height = 900, 320
            image = Image.new("RGB", (width, height), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((50, 20, width - 20, height - 40), outline="black")
            hazards = sorted({s.hazard for s in history})
            colors = ["red", "blue", "green", "purple", "orange", "black"]
            t0, t1 = min(s.timestamp for s in history), max(s.timestamp for s in history)
            span = max(t1 - t0, 1e-9)
            for hazard, color in zip(hazards, colors, strict=False):
                points = []
                for score in history:
                    if score.hazard != hazard:
                        continue
                    x = 50 + int((score.timestamp - t0) / span * (width - 70))
                    y = height - 40 - int(score.probability * (height - 60))
                    points.append((x, y))
                if len(points) > 1:
                    draw.line(points, fill=color, width=2)
            image.save(output)
        except Exception:
            print(f"Could not save risk timeline plot: {exc}")


@demo_app.command("demo")
def demo(input_path: Path | None = typer.Option(None, "--input")) -> None:
    alerts = run_demo(input_path)
    typer.echo(f"Demo complete. Alerts generated: {len(alerts)}")


if __name__ == "__main__":
    demo_app()
