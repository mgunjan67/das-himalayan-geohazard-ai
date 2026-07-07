from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml

app = typer.Typer()


BASELINES = {
    "rainfall_only": {
        "score": "rain_6h_mm",
        "watch": 2.0,
        "warning": 5.0,
        "min_rain_6h_mm": 0.0,
        "description": "Rainfall accumulation threshold only.",
    },
    "das_only": {
        "score": "das_risk_score",
        "watch": 2.5,
        "warning": 3.5,
        "min_rain_6h_mm": 0.0,
        "description": "DAS strain-rate anomaly score without rainfall gating.",
    },
    "das_rain_gated": {
        "score": "das_risk_score",
        "watch": 2.5,
        "warning": 3.5,
        "min_rain_6h_mm": 0.5,
        "description": "DAS strain-rate anomaly with a permissive 6-hour rainfall gate.",
    },
    "das_rain_strict": {
        "score": "das_risk_score",
        "watch": 3.0,
        "warning": 4.0,
        "min_rain_6h_mm": 1.0,
        "description": "DAS strain-rate anomaly with stricter thresholds and rainfall gate.",
    },
}


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for event in config["critical_events"].values():
        event["time"] = pd.Timestamp(event["time"])
    return config


def _compute_das_risk(df: pd.DataFrame, baseline_hours: float) -> pd.DataFrame:
    first_time = df["window_end"].min()
    baseline_end = first_time + timedelta(seconds=float(baseline_hours) * 3600.0)
    baseline = df[df["window_end"] <= baseline_end]
    log_rms = np.log10(df["rms"].clip(lower=1e-18))
    log_p95 = np.log10(df["p95_abs"].clip(lower=1e-18))
    base_log_rms = np.log10(baseline["rms"].clip(lower=1e-18))
    base_log_p95 = np.log10(baseline["p95_abs"].clip(lower=1e-18))
    rms_center = float(base_log_rms.median())
    rms_scale = float((base_log_rms - rms_center).abs().median() * 1.4826)
    p95_center = float(base_log_p95.median())
    p95_scale = float((base_log_p95 - p95_center).abs().median() * 1.4826)
    df = df.copy()
    df["rms_z"] = (log_rms - rms_center) / max(rms_scale, 1e-12)
    df["p95_z"] = (log_p95 - p95_center) / max(p95_scale, 1e-12)
    df["rain_6h_scaled"] = df["rain_6h_mm"].fillna(0.0) / max(float(df["rain_6h_mm"].quantile(0.95)), 1e-6)
    df["das_risk_score"] = (
        0.45 * df["rms_z"].clip(lower=0)
        + 0.35 * df["p95_z"].clip(lower=0)
        + 0.20 * df["rain_6h_scaled"].clip(lower=0, upper=2)
    )
    return df


def _aggregate_timeline(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("window_end", as_index=False)
        .agg(
            das_risk_score=("das_risk_score", "max"),
            rain_6h_mm=("rain_6h_mm", "max"),
            saa_eastern_max=("saa_relative_max_displacement_eastern", "max"),
            saa_western_max=("saa_relative_max_displacement_western", "max"),
        )
        .sort_values("window_end")
    )


def _state_timeline(timeline: pd.DataFrame, baseline: dict[str, Any]) -> pd.DataFrame:
    out = timeline.copy()
    score = out[baseline["score"]]
    rain_gate = out["rain_6h_mm"].fillna(0.0) >= float(baseline["min_rain_6h_mm"])
    out["state"] = "normal"
    out.loc[(score >= baseline["watch"]) & rain_gate, "state"] = "watch"
    out.loc[(score >= baseline["warning"]) & rain_gate, "state"] = "warning"
    out["score"] = score
    return out


def _alerts_from_timeline(
    timeline: pd.DataFrame,
    persistence_windows: int,
    cooldown_minutes: float,
) -> pd.DataFrame:
    rows = []
    recent: list[str] = []
    last_alert_time: pd.Timestamp | None = None
    cooldown = timedelta(seconds=float(cooldown_minutes) * 60.0)
    for row in timeline.itertuples(index=False):
        recent.append(row.state)
        recent = recent[-persistence_windows:]
        if len(recent) < persistence_windows:
            continue
        if last_alert_time is not None and row.window_end - last_alert_time < cooldown:
            continue
        if all(state == "warning" for state in recent):
            severity = "WARNING"
        elif all(state in {"watch", "warning"} for state in recent):
            severity = "WATCH"
        else:
            continue
        rows.append(
            {
                "timestamp": row.window_end,
                "severity": severity,
                "score": float(row.score),
                "rain_6h_mm": float(row.rain_6h_mm),
            }
        )
        last_alert_time = row.window_end
    return pd.DataFrame(rows)


def _first(alerts: pd.DataFrame, severities: set[str], before: pd.Timestamp | None = None) -> pd.Timestamp | None:
    if alerts.empty:
        return None
    subset = alerts[alerts["severity"].isin(severities)]
    if before is not None:
        subset = subset[subset["timestamp"] <= before]
    if subset.empty:
        return None
    return pd.Timestamp(subset["timestamp"].iloc[0])


def _lead_hours(event_time: pd.Timestamp, alert_time: pd.Timestamp | None) -> float | None:
    if alert_time is None:
        return None
    return float((event_time - alert_time).total_seconds() / 3600.0)


@app.command()
def main(
    features: Path = typer.Option(Path("data/processed/hollin_hill/window_features_60s.csv"), "--features"),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    output: Path = typer.Option(Path("reports/metrics/hollin_hill_baseline_comparison.csv"), "--output"),
    figure_output: Path = typer.Option(Path("reports/figures/hollin_hill_baseline_comparison.png"), "--figure-output"),
    baseline_hours: float = typer.Option(18.0, "--baseline-hours"),
    persistence_windows: int = typer.Option(5, "--persistence-windows"),
    cooldown_minutes: float = typer.Option(90.0, "--cooldown-minutes"),
) -> None:
    config = _load_config(phase_config)
    events = config["critical_events"]
    rainfall_start = events["rainfall_start"]["time"]
    head_onset = events["approximate_head_scarp_onset"]["time"]
    rupture = events["rupture_zone_triggering"]["time"]
    peak = events["peak_rupture_zone_strain_rate"]["time"]

    df = pd.read_csv(features, parse_dates=["window_start", "window_end"])
    if "valid_fraction" in df.columns:
        df = df[df["valid_fraction"] >= 0.5].copy()
    df = _compute_das_risk(df.sort_values(["window_end", "section"]), baseline_hours=baseline_hours)
    base_timeline = _aggregate_timeline(df)

    summaries = []
    timelines = {}
    for name, spec in BASELINES.items():
        timeline = _state_timeline(base_timeline, spec)
        alerts = _alerts_from_timeline(timeline, persistence_windows, cooldown_minutes)
        first_watch = _first(alerts, {"WATCH", "WARNING"})
        first_warning = _first(alerts, {"WARNING"})
        first_watch_before_head = _first(alerts, {"WATCH", "WARNING"}, before=head_onset)
        first_warning_before_rupture = _first(alerts, {"WARNING"}, before=rupture)
        summaries.append(
            {
                "baseline": name,
                "description": spec["description"],
                "n_alerts": int(len(alerts)),
                "n_watch_alerts": int((alerts["severity"] == "WATCH").sum()) if not alerts.empty else 0,
                "n_warning_alerts": int((alerts["severity"] == "WARNING").sum()) if not alerts.empty else 0,
                "false_alerts_before_rainfall": int((alerts["timestamp"] < rainfall_start).sum()) if not alerts.empty else 0,
                "first_watch_or_warning": None if first_watch is None else first_watch.isoformat(),
                "first_warning": None if first_warning is None else first_warning.isoformat(),
                "lead_hours_first_watch_to_head_scarp_onset": _lead_hours(head_onset, first_watch_before_head),
                "lead_hours_first_warning_to_rupture": _lead_hours(rupture, first_warning_before_rupture),
                "lead_hours_first_warning_to_peak": _lead_hours(peak, first_warning),
                "time_under_watch_or_warning_hours": float((timeline["state"].isin(["watch", "warning"]).sum() * 30.0) / 3600.0),
                "time_under_warning_hours": float(((timeline["state"] == "warning").sum() * 30.0) / 3600.0),
            }
        )
        timelines[name] = timeline

    summary = pd.DataFrame(summaries)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)

    fig, axes = plt.subplots(len(BASELINES), 1, figsize=(13, 10), sharex=True)
    if len(BASELINES) == 1:
        axes = [axes]
    for ax, (name, timeline) in zip(axes, timelines.items(), strict=False):
        ax.plot(timeline["window_end"], timeline["score"], color="#7c2d12", linewidth=0.9)
        for event_name, event in events.items():
            ax.axvline(event["time"], color="#111827", linestyle=":", linewidth=0.8, alpha=0.8)
        spec = BASELINES[name]
        ax.axhline(spec["watch"], color="#b45309", linestyle="--", linewidth=0.8)
        ax.axhline(spec["warning"], color="#991b1b", linestyle="--", linewidth=0.8)
        ax.set_ylabel(name.replace("_", "\n"))
        ax.grid(True, alpha=0.25)
    axes[0].set_title("Hollin Hill baseline comparison")
    axes[-1].set_xlabel("Time")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_output, dpi=180)

    print(f"Wrote baseline comparison: {output}")
    print(f"Wrote baseline comparison figure: {figure_output}")
    print(summary[["baseline", "n_alerts", "false_alerts_before_rainfall", "lead_hours_first_watch_to_head_scarp_onset", "lead_hours_first_warning_to_rupture"]].to_string(index=False))


if __name__ == "__main__":
    app()
