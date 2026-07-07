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


def _alert_replay(
    timeline: pd.DataFrame,
    watch_threshold: float,
    warning_threshold: float,
    min_rain_6h_mm: float,
    persistence_windows: int,
    cooldown_minutes: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = timeline.copy()
    rain_gate = out["rain_6h_mm"].fillna(0.0) >= min_rain_6h_mm
    out["state"] = "normal"
    out.loc[(out["probability"] >= watch_threshold) & rain_gate, "state"] = "watch"
    out.loc[(out["probability"] >= warning_threshold) & rain_gate, "state"] = "warning"

    rows = []
    recent: list[str] = []
    last_alert_time: pd.Timestamp | None = None
    cooldown = timedelta(seconds=float(cooldown_minutes) * 60.0)
    for row in out.itertuples(index=False):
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
            }
        )
        last_alert_time = row.window_end
    return out, pd.DataFrame(rows)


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


def _best_operating_points(sensitivity: pd.DataFrame) -> pd.DataFrame:
    df = sensitivity.copy()
    df["has_warning_lead"] = df["lead_hours_first_warning_to_rupture"].fillna(-999.0) > 0
    df["objective"] = (
        df["lead_hours_first_warning_to_rupture"].fillna(-20.0)
        - 0.05 * df["time_under_warning_hours"].fillna(0.0)
        - 10.0 * df["false_alerts_before_rainfall"].fillna(0.0)
    )
    rows = []
    for (feature_set, model), group in df.groupby(["feature_set", "model"]):
        candidates = group[(group["false_alerts_before_rainfall"] == 0) & group["has_warning_lead"]]
        if candidates.empty:
            candidates = group[group["false_alerts_before_rainfall"] == group["false_alerts_before_rainfall"].min()]
        rows.append(candidates.sort_values("objective", ascending=False).iloc[0])
    return pd.DataFrame(rows).drop(columns=["has_warning_lead", "objective"])


def _plot_sensitivity(sensitivity: pd.DataFrame, output: Path) -> None:
    if sensitivity.empty:
        return
    methods = list(sensitivity[["feature_set", "model"]].drop_duplicates().itertuples(index=False, name=None))
    ncols = 2
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, max(4, 4 * nrows)), squeeze=False, sharey=True)
    for ax, (feature_set, model) in zip(axes.ravel(), methods, strict=False):
        group = sensitivity[(sensitivity["feature_set"] == feature_set) & (sensitivity["model"] == model)]
        sc = ax.scatter(
            group["false_alerts_before_rainfall"],
            group["lead_hours_first_warning_to_rupture"],
            c=group["time_under_warning_hours"],
            s=45 + 7 * group["n_alerts"],
            cmap="viridis",
            alpha=0.85,
            edgecolor="black",
            linewidth=0.25,
        )
        ax.axhline(0, color="#991b1b", linestyle="--", linewidth=0.8)
        ax.set_title(f"{feature_set}/{model}", fontsize=9)
        ax.set_xlabel("pre-rain false alerts")
        ax.grid(True, alpha=0.25)
    for ax in axes.ravel()[len(methods):]:
        ax.set_axis_off()
    axes[0, 0].set_ylabel("WARNING lead to rupture (h)")
    fig.subplots_adjust(right=0.90, wspace=0.25, hspace=0.35)
    cax = fig.add_axes([0.92, 0.16, 0.015, 0.70])
    fig.colorbar(sc, cax=cax, label="time under WARNING (h)")
    fig.suptitle("Hollin Hill Temporal Sequence Threshold Sensitivity", y=0.98)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


@app.command()
def main(
    predictions: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_predictions.csv"),
        "--predictions",
    ),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    sensitivity_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_threshold_sensitivity.csv"),
        "--sensitivity-output",
    ),
    operating_points_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_operating_points.csv"),
        "--operating-points-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_sequence_threshold_sensitivity.png"),
        "--figure-output",
    ),
    split: str = typer.Option("test", "--split"),
    persistence_windows: int = typer.Option(2, "--persistence-windows"),
    cooldown_minutes: float = typer.Option(90.0, "--cooldown-minutes"),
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
    watch_thresholds = [0.15, 0.25, 0.35, 0.45, 0.55]
    warning_thresholds = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    min_rain_values = [0.0, 0.5, 1.0]
    for (feature_set, model), group in df.groupby(["feature_set", "model"]):
        timeline = (
            group.groupby("window_end", as_index=False)
            .agg(
                probability=("probability", "max"),
                phase=("phase", "first"),
                target=("target", "max"),
                rain_6h_mm=("rain_6h_mm", "max"),
            )
            .sort_values("window_end")
        )
        for min_rain in min_rain_values:
            for watch in watch_thresholds:
                for warning in warning_thresholds:
                    if warning <= watch:
                        continue
                    replay, alerts = _alert_replay(
                        timeline,
                        watch_threshold=watch,
                        warning_threshold=warning,
                        min_rain_6h_mm=min_rain,
                        persistence_windows=persistence_windows,
                        cooldown_minutes=cooldown_minutes,
                    )
                    first_watch = _first(alerts, {"WATCH", "WARNING"})
                    first_warning = _first(alerts, {"WARNING"})
                    first_watch_before_head = _first(alerts, {"WATCH", "WARNING"}, before=head_onset)
                    first_warning_before_rupture = _first(alerts, {"WARNING"}, before=rupture)
                    rows.append(
                        {
                            "feature_set": feature_set,
                            "model": model,
                            "watch_threshold": watch,
                            "warning_threshold": warning,
                            "min_rain_6h_mm": min_rain,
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
                                replay["state"].isin(["watch", "warning"]).sum() * sample_step_seconds / 3600.0
                            ),
                            "time_under_warning_hours": float(
                                (replay["state"] == "warning").sum() * sample_step_seconds / 3600.0
                            ),
                        }
                    )

    sensitivity = pd.DataFrame(rows)
    operating = _best_operating_points(sensitivity)
    sensitivity_output.parent.mkdir(parents=True, exist_ok=True)
    operating_points_output.parent.mkdir(parents=True, exist_ok=True)
    sensitivity.to_csv(sensitivity_output, index=False)
    operating.to_csv(operating_points_output, index=False)
    _plot_sensitivity(sensitivity, figure_output)

    print(f"Wrote sequence threshold sensitivity: {sensitivity_output}")
    print(f"Wrote sequence operating points: {operating_points_output}")
    print(f"Wrote sequence threshold figure: {figure_output}")
    print(
        operating[
            [
                "feature_set",
                "model",
                "watch_threshold",
                "warning_threshold",
                "min_rain_6h_mm",
                "false_alerts_before_rainfall",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    app()
