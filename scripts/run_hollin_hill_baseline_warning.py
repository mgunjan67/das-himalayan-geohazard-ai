from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

app = typer.Typer()


def _robust_z(series: pd.Series, center: float, scale: float) -> pd.Series:
    return (series - center) / max(scale, 1e-12)


@app.command()
def main(
    features: Path = typer.Option(
        Path("data/processed/hollin_hill/window_features_60s.csv"),
        "--features",
    ),
    risk_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_baseline_risk_timeline.csv"),
        "--risk-output",
    ),
    alerts_output: Path = typer.Option(
        Path("reports/hollin_hill_baseline_alerts.jsonl"),
        "--alerts-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_baseline_warning.png"),
        "--figure-output",
    ),
    baseline_hours: float = typer.Option(18.0, "--baseline-hours"),
    watch_threshold: float = typer.Option(2.5, "--watch-threshold"),
    warning_threshold: float = typer.Option(3.5, "--warning-threshold"),
    persistence_windows: int = typer.Option(5, "--persistence-windows"),
    cooldown_minutes: float = typer.Option(90.0, "--cooldown-minutes"),
    min_rain_6h_mm: float = typer.Option(0.5, "--min-rain-6h-mm"),
) -> None:
    df = pd.read_csv(features, parse_dates=["window_start", "window_end"])
    df = df.sort_values(["window_end", "section"]).reset_index(drop=True)
    if "valid_fraction" in df.columns:
        df = df[df["valid_fraction"] >= 0.5].copy()
    first_time = df["window_end"].min()
    baseline_end = first_time + timedelta(seconds=float(baseline_hours) * 3600.0)
    baseline = df[df["window_end"] <= baseline_end]
    if len(baseline) < 10:
        raise ValueError("Not enough baseline windows; increase baseline_hours or check features.")

    log_rms = np.log10(df["rms"].clip(lower=1e-18))
    log_p95 = np.log10(df["p95_abs"].clip(lower=1e-18))
    base_log_rms = np.log10(baseline["rms"].clip(lower=1e-18))
    base_log_p95 = np.log10(baseline["p95_abs"].clip(lower=1e-18))
    rms_center = float(base_log_rms.median())
    rms_scale = float((base_log_rms - rms_center).abs().median() * 1.4826)
    p95_center = float(base_log_p95.median())
    p95_scale = float((base_log_p95 - p95_center).abs().median() * 1.4826)

    df["rms_z"] = _robust_z(log_rms, rms_center, rms_scale)
    df["p95_z"] = _robust_z(log_p95, p95_center, p95_scale)
    df["rain_6h_scaled"] = df["rain_6h_mm"].fillna(0.0) / max(float(df["rain_6h_mm"].quantile(0.95)), 1e-6)
    df["risk_score"] = (
        0.45 * df["rms_z"].clip(lower=0)
        + 0.35 * df["p95_z"].clip(lower=0)
        + 0.20 * df["rain_6h_scaled"].clip(lower=0, upper=2)
    )

    timeline = (
        df.groupby("window_end", as_index=False)
        .agg(
            risk_score=("risk_score", "max"),
            mean_risk=("risk_score", "mean"),
            max_rms=("rms", "max"),
            rain_6h_mm=("rain_6h_mm", "max"),
            saa_eastern_max=("saa_relative_max_displacement_eastern", "max"),
            saa_western_max=("saa_relative_max_displacement_western", "max"),
        )
        .sort_values("window_end")
    )
    rainfall_gate = timeline["rain_6h_mm"].fillna(0.0) >= min_rain_6h_mm
    timeline["state"] = "normal"
    timeline.loc[(timeline["risk_score"] >= watch_threshold) & rainfall_gate, "state"] = "watch"
    timeline.loc[(timeline["risk_score"] >= warning_threshold) & rainfall_gate, "state"] = "warning"

    alerts = []
    recent_states: list[str] = []
    last_alert_time: pd.Timestamp | None = None
    cooldown = timedelta(seconds=float(cooldown_minutes) * 60.0)
    for row in timeline.itertuples(index=False):
        recent_states.append(row.state)
        recent_states = recent_states[-persistence_windows:]
        if len(recent_states) < persistence_windows:
            continue
        if last_alert_time is not None and row.window_end - last_alert_time < cooldown:
            continue
        if all(state == "warning" for state in recent_states):
            severity = "WARNING"
        elif all(state in {"watch", "warning"} for state in recent_states):
            severity = "WATCH"
        else:
            continue
        alert = {
            "timestamp": row.window_end.isoformat(),
            "severity": severity,
            "hazard": "landslide_deformation",
            "risk_score": float(row.risk_score),
            "rain_6h_mm": float(row.rain_6h_mm) if np.isfinite(row.rain_6h_mm) else None,
            "explanation": (
                f"{severity} triggered after {persistence_windows} persistent windows; "
                f"risk={row.risk_score:.2f}, watch={watch_threshold:.2f}, "
                f"warning={warning_threshold:.2f}, rain_6h>={min_rain_6h_mm:.2f} mm."
            ),
        }
        alerts.append(alert)
        last_alert_time = row.window_end

    risk_output.parent.mkdir(parents=True, exist_ok=True)
    alerts_output.parent.mkdir(parents=True, exist_ok=True)
    figure_output.parent.mkdir(parents=True, exist_ok=True)
    timeline.to_csv(risk_output, index=False)
    with alerts_output.open("w", encoding="utf-8") as handle:
        for alert in alerts:
            handle.write(json.dumps(alert) + "\n")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
    axes[0].plot(timeline["window_end"], timeline["risk_score"], color="#9b2226", linewidth=1.1)
    axes[0].axhline(watch_threshold, color="#ca6702", linestyle="--", linewidth=1, label="watch")
    axes[0].axhline(warning_threshold, color="#ae2012", linestyle="--", linewidth=1, label="warning")
    for alert in alerts:
        axes[0].axvline(pd.Timestamp(alert["timestamp"]), color="#001219", alpha=0.35, linewidth=0.8)
    axes[0].set_ylabel("risk score")
    axes[0].legend(loc="upper left")

    axes[1].bar(timeline["window_end"], timeline["rain_6h_mm"], width=0.02, color="#3274a1")
    axes[1].set_ylabel("rain 6h\nmm")

    axes[2].plot(timeline["window_end"], timeline["saa_eastern_max"], label="eastern", linewidth=1)
    axes[2].plot(timeline["window_end"], timeline["saa_western_max"], label="western", linewidth=1)
    axes[2].set_ylabel("SAA rel.\ndisp.")
    axes[2].set_xlabel("Time")
    axes[2].legend(loc="upper left")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_output, dpi=180)

    print(f"Wrote risk timeline: {risk_output}")
    print(f"Wrote alerts: {alerts_output} ({len(alerts)} alerts)")
    print(f"Wrote warning figure: {figure_output}")


if __name__ == "__main__":
    app()
