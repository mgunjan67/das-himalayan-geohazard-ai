from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml

app = typer.Typer()


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for event in config["critical_events"].values():
        event["time"] = pd.Timestamp(event["time"])
    return config


def _alerts(
    timeline: pd.DataFrame,
    watch_threshold: float,
    warning_threshold: float,
    persistence_windows: int,
    cooldown_minutes: float,
    min_rain_6h_mm: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    timeline = timeline.copy()
    rain_gate = timeline["rain_6h_mm"].fillna(0.0) >= min_rain_6h_mm
    timeline["state"] = "normal"
    timeline.loc[(timeline["probability"] >= watch_threshold) & rain_gate, "state"] = "watch"
    timeline.loc[(timeline["probability"] >= warning_threshold) & rain_gate, "state"] = "warning"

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
                "probability": float(row.probability),
                "rain_6h_mm": float(row.rain_6h_mm),
                "phase": row.phase,
            }
        )
        last_alert_time = row.window_end
    return timeline, pd.DataFrame(rows)


def _first(alerts: pd.DataFrame, severities: set[str], before: pd.Timestamp | None = None) -> pd.Timestamp | None:
    if alerts.empty:
        return None
    subset = alerts[alerts["severity"].isin(severities)]
    if before is not None:
        subset = subset[subset["timestamp"] <= before]
    if subset.empty:
        return None
    return pd.Timestamp(subset["timestamp"].iloc[0])


def _lead(event_time: pd.Timestamp, alert_time: pd.Timestamp | None) -> float | None:
    if alert_time is None:
        return None
    return float((event_time - alert_time).total_seconds() / 3600.0)


@app.command()
def main(
    predictions: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_predictions.csv"),
        "--predictions",
    ),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_warning_comparison.csv"),
        "--output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_sequence_warning_comparison.png"),
        "--figure-output",
    ),
    split: str = typer.Option("test", "--split"),
    watch_threshold: float = typer.Option(0.35, "--watch-threshold"),
    warning_threshold: float = typer.Option(0.55, "--warning-threshold"),
    persistence_windows: int = typer.Option(2, "--persistence-windows"),
    cooldown_minutes: float = typer.Option(90.0, "--cooldown-minutes"),
    min_rain_6h_mm: float = typer.Option(0.5, "--min-rain-6h-mm"),
    sample_step_seconds: float = typer.Option(300.0, "--sample-step-seconds"),
) -> None:
    config = _load_config(phase_config)
    events = config["critical_events"]
    rainfall_start = events["rainfall_start"]["time"]
    head_onset = events["approximate_head_scarp_onset"]["time"]
    rupture = events["rupture_zone_triggering"]["time"]
    peak = events["peak_rupture_zone_strain_rate"]["time"]

    df = pd.read_csv(predictions, parse_dates=["window_start", "window_end"])
    df = df[df["split"] == split].copy()
    if df.empty:
        raise ValueError(f"No sequence predictions found for split={split!r}.")

    rows = []
    timelines: dict[str, pd.DataFrame] = {}
    for (feature_set, model), group in df.groupby(["feature_set", "model"]):
        timeline = (
            group.groupby("window_end", as_index=False)
            .agg(
                probability=("probability", "max"),
                phase=("phase", "first"),
                target=("target", "max"),
                rain_6h_mm=("rain_6h_mm", "max"),
                saa_eastern_max=("saa_relative_max_displacement_eastern", "max"),
                saa_western_max=("saa_relative_max_displacement_western", "max"),
            )
            .sort_values("window_end")
        )
        timeline, alerts = _alerts(
            timeline,
            watch_threshold=watch_threshold,
            warning_threshold=warning_threshold,
            persistence_windows=persistence_windows,
            cooldown_minutes=cooldown_minutes,
            min_rain_6h_mm=min_rain_6h_mm,
        )
        first_watch = _first(alerts, {"WATCH", "WARNING"})
        first_warning = _first(alerts, {"WARNING"})
        first_watch_before_head = _first(alerts, {"WATCH", "WARNING"}, before=head_onset)
        first_warning_before_rupture = _first(alerts, {"WARNING"}, before=rupture)
        rows.append(
            {
                "feature_set": feature_set,
                "model": model,
                "split": split,
                "n_alerts": int(len(alerts)),
                "n_watch_alerts": int((alerts["severity"] == "WATCH").sum()) if not alerts.empty else 0,
                "n_warning_alerts": int((alerts["severity"] == "WARNING").sum()) if not alerts.empty else 0,
                "false_alerts_before_rainfall": int((alerts["timestamp"] < rainfall_start).sum()) if not alerts.empty else 0,
                "first_watch_or_warning": None if first_watch is None else first_watch.isoformat(),
                "first_warning": None if first_warning is None else first_warning.isoformat(),
                "lead_hours_first_watch_to_head_scarp_onset": _lead(head_onset, first_watch_before_head),
                "lead_hours_first_warning_to_rupture": _lead(rupture, first_warning_before_rupture),
                "lead_hours_first_warning_to_peak": _lead(peak, first_warning),
                "time_under_watch_or_warning_hours": float(
                    timeline["state"].isin(["watch", "warning"]).sum() * sample_step_seconds / 3600.0
                ),
                "time_under_warning_hours": float(
                    (timeline["state"] == "warning").sum() * sample_step_seconds / 3600.0
                ),
            }
        )
        timelines[f"{feature_set}/{model}"] = timeline

    summary = pd.DataFrame(rows).sort_values(
        ["false_alerts_before_rainfall", "lead_hours_first_warning_to_rupture", "lead_hours_first_watch_to_head_scarp_onset"],
        ascending=[True, False, False],
        na_position="last",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)

    fig, axes = plt.subplots(len(summary), 1, figsize=(13, max(5, 2.8 * len(summary))), sharex=True)
    if len(summary) == 1:
        axes = [axes]
    for ax, row in zip(axes, summary.itertuples(index=False), strict=False):
        key = f"{row.feature_set}/{row.model}"
        timeline = timelines[key]
        ax.plot(timeline["window_end"], timeline["probability"], color="#111827", linewidth=1)
        ax.axhline(watch_threshold, color="#b45309", linestyle="--", linewidth=0.8)
        ax.axhline(warning_threshold, color="#991b1b", linestyle="--", linewidth=0.8)
        for event in events.values():
            ax.axvline(event["time"], color="#111827", linestyle=":", linewidth=0.8, alpha=0.75)
        ax.set_ylabel(key.replace("/", "\n"), fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.25)
    axes[0].set_title("Hollin Hill real-DAS temporal sequence warning replay")
    axes[-1].set_xlabel("Time")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figure_output, dpi=180)
    plt.close(fig)

    print(f"Wrote sequence warning comparison: {output}")
    print(f"Wrote sequence warning figure: {figure_output}")
    print(
        summary[
            [
                "feature_set",
                "model",
                "n_alerts",
                "false_alerts_before_rainfall",
                "lead_hours_first_watch_to_head_scarp_onset",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    app()
