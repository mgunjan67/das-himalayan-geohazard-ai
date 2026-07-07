from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import typer
import yaml

app = typer.Typer()


def _read_alerts(path: Path) -> pd.DataFrame:
    rows = []
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        return pd.DataFrame(columns=["timestamp", "severity", "hazard", "risk_score"])
    alerts = pd.DataFrame(rows)
    alerts["timestamp"] = pd.to_datetime(alerts["timestamp"])
    return alerts.sort_values("timestamp")


def _load_phase_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for phase in config["phase_definitions"]:
        phase["start"] = pd.Timestamp(phase["start"])
        phase["end"] = pd.Timestamp(phase["end"])
    for event in config["critical_events"].values():
        event["time"] = pd.Timestamp(event["time"])
    return config


def _assign_phase(timestamps: pd.Series, phases: list[dict[str, Any]]) -> pd.Series:
    assigned = pd.Series("unlabeled", index=timestamps.index, dtype=object)
    for phase in phases:
        mask = (timestamps >= phase["start"]) & (timestamps < phase["end"])
        assigned.loc[mask] = phase["name"]
    return assigned


def _lead_hours(event_time: pd.Timestamp, alert_time: pd.Timestamp | None) -> float | None:
    if alert_time is None:
        return None
    return float((event_time - alert_time).total_seconds() / 3600.0)


def _first_alert(alerts: pd.DataFrame, severities: set[str], before: pd.Timestamp | None = None) -> pd.Timestamp | None:
    if alerts.empty:
        return None
    subset = alerts[alerts["severity"].isin(severities)]
    if before is not None:
        subset = subset[subset["timestamp"] <= before]
    if subset.empty:
        return None
    return pd.Timestamp(subset["timestamp"].iloc[0])


def _time_step_seconds(timeline: pd.DataFrame) -> float:
    diffs = timeline["window_end"].sort_values().diff().dropna().dt.total_seconds()
    if diffs.empty:
        return 0.0
    return float(diffs.median())


@app.command()
def main(
    risk_timeline: Path = typer.Option(
        Path("reports/metrics/hollin_hill_baseline_risk_timeline.csv"),
        "--risk-timeline",
    ),
    alerts_path: Path = typer.Option(
        Path("reports/hollin_hill_baseline_alerts.jsonl"),
        "--alerts",
    ),
    phase_config: Path = typer.Option(
        Path("configs/hollin_hill_event_phases.yaml"),
        "--phase-config",
    ),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_warning_evaluation.json"),
        "--metrics-output",
    ),
    phase_timeline_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_phase_timeline.csv"),
        "--phase-timeline-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_warning_evaluation.png"),
        "--figure-output",
    ),
) -> None:
    timeline = pd.read_csv(risk_timeline, parse_dates=["window_end"]).sort_values("window_end")
    alerts = _read_alerts(alerts_path)
    config = _load_phase_config(phase_config)
    phases = config["phase_definitions"]

    timeline["phase"] = _assign_phase(timeline["window_end"], phases)
    if not alerts.empty:
        alerts["phase"] = _assign_phase(alerts["timestamp"], phases)

    step_seconds = _time_step_seconds(timeline)
    state_counts = timeline["state"].value_counts().to_dict()
    phase_rows = []
    for phase_name, group in timeline.groupby("phase", sort=False):
        duration_hours = len(group) * step_seconds / 3600.0
        alerting = group[group["state"].isin(["watch", "warning"])]
        warning = group[group["state"] == "warning"]
        phase_rows.append(
            {
                "phase": phase_name,
                "duration_hours": duration_hours,
                "time_under_watch_or_warning_hours": len(alerting) * step_seconds / 3600.0,
                "time_under_warning_hours": len(warning) * step_seconds / 3600.0,
                "max_risk_score": float(group["risk_score"].max()),
                "mean_risk_score": float(group["risk_score"].mean()),
                "max_rain_6h_mm": float(group["rain_6h_mm"].max()),
                "n_alerts": int((alerts["phase"] == phase_name).sum()) if not alerts.empty else 0,
            }
        )
    phase_metrics = pd.DataFrame(phase_rows)

    events = config["critical_events"]
    first_watch = _first_alert(alerts, {"WATCH", "WARNING"}) if not alerts.empty else None
    first_warning = _first_alert(alerts, {"WARNING"}) if not alerts.empty else None
    head_onset = events["approximate_head_scarp_onset"]["time"]
    rupture = events["rupture_zone_triggering"]["time"]
    rainfall = events["rainfall_start"]["time"]
    peak = events["peak_rupture_zone_strain_rate"]["time"]

    first_watch_before_head = _first_alert(alerts, {"WATCH", "WARNING"}, before=head_onset)
    first_warning_before_rupture = _first_alert(alerts, {"WARNING"}, before=rupture)
    false_alerts_before_rainfall = int((alerts["timestamp"] < rainfall).sum()) if not alerts.empty else 0

    metrics = {
        "dataset": config["dataset"],
        "phase_config": str(phase_config),
        "phase_source_note": config["source_note"],
        "timeline_rows": int(len(timeline)),
        "timeline_step_seconds_median": step_seconds,
        "state_counts": {str(k): int(v) for k, v in state_counts.items()},
        "n_alerts": int(len(alerts)),
        "n_watch_alerts": int((alerts["severity"] == "WATCH").sum()) if not alerts.empty else 0,
        "n_warning_alerts": int((alerts["severity"] == "WARNING").sum()) if not alerts.empty else 0,
        "false_alerts_before_rainfall": false_alerts_before_rainfall,
        "first_watch_or_warning": None if first_watch is None else first_watch.isoformat(),
        "first_warning": None if first_warning is None else first_warning.isoformat(),
        "first_watch_before_head_scarp_onset": None
        if first_watch_before_head is None
        else first_watch_before_head.isoformat(),
        "first_warning_before_rupture": None
        if first_warning_before_rupture is None
        else first_warning_before_rupture.isoformat(),
        "lead_hours_first_watch_to_head_scarp_onset": _lead_hours(head_onset, first_watch_before_head),
        "lead_hours_first_warning_to_rupture": _lead_hours(rupture, first_warning_before_rupture),
        "lead_hours_first_warning_to_peak_strain_rate": _lead_hours(peak, first_warning),
        "phase_metrics": phase_metrics.to_dict(orient="records"),
        "interpretation_limits": [
            "Event-phase timestamps are approximate literature-derived intervals, not dense expert labels.",
            "Positive lead time means the alert preceded the approximate event time; negative lead time means it lagged.",
            "These metrics evaluate retrospective replay behavior, not operational deployment performance.",
        ],
    }

    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    phase_timeline_output.parent.mkdir(parents=True, exist_ok=True)
    figure_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    timeline.to_csv(phase_timeline_output, index=False)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    phase_colors = {
        "background": "#f8f9fa",
        "rainfall_loading": "#dbeafe",
        "head_scarp_initiation": "#fef3c7",
        "rupture_triggering": "#fed7aa",
        "retrogression_and_peak_deformation": "#fecaca",
        "post_peak_stabilization": "#dcfce7",
    }
    for ax in axes:
        for phase in phases:
            ax.axvspan(
                phase["start"],
                phase["end"],
                color=phase_colors.get(phase["name"], "#eeeeee"),
                alpha=0.45,
                linewidth=0,
            )

    axes[0].plot(timeline["window_end"], timeline["risk_score"], color="#7f1d1d", linewidth=1.0)
    if not alerts.empty:
        for alert in alerts.itertuples(index=False):
            color = "#991b1b" if alert.severity == "WARNING" else "#b45309"
            axes[0].axvline(alert.timestamp, color=color, alpha=0.35, linewidth=0.8)
    for name, event in events.items():
        axes[0].axvline(event["time"], color="#111827", linestyle=":", linewidth=1)
        axes[0].text(event["time"], axes[0].get_ylim()[1], name.replace("_", "\n"), va="top", ha="center", fontsize=7)
    axes[0].set_ylabel("risk score")
    axes[0].set_title("Hollin Hill baseline warning evaluation with approximate event phases")

    axes[1].bar(timeline["window_end"], timeline["rain_6h_mm"], width=0.02, color="#2563eb")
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

    print(f"Wrote evaluation metrics: {metrics_output}")
    print(f"Wrote phase timeline: {phase_timeline_output}")
    print(f"Wrote evaluation figure: {figure_output}")
    print(
        "Lead hours: "
        f"WATCH to head scarp={metrics['lead_hours_first_watch_to_head_scarp_onset']}, "
        f"WARNING to rupture={metrics['lead_hours_first_warning_to_rupture']}"
    )


if __name__ == "__main__":
    app()
