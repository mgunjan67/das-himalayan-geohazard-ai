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


def _alert_replay(
    timeline: pd.DataFrame,
    score_col: str,
    watch_threshold: float,
    warning_threshold: float,
    min_rain_6h_mm: float,
    persistence_windows: int,
    cooldown_minutes: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = timeline.copy()
    rain_gate = out["rain_6h_mm"].fillna(0.0) >= min_rain_6h_mm
    out["state"] = "normal"
    out.loc[(out[score_col] >= watch_threshold) & rain_gate, "state"] = "watch"
    out.loc[(out[score_col] >= warning_threshold) & rain_gate, "state"] = "warning"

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
                "score": float(getattr(row, score_col)),
                "rain_6h_mm": float(row.rain_6h_mm),
            }
        )
        last_alert_time = row.window_end
    return out, pd.DataFrame(rows)


def _first_alert(alerts: pd.DataFrame, severities: set[str], before: pd.Timestamp | None = None) -> pd.Timestamp | None:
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


def _evaluate_threshold_grid(
    method: str,
    timeline: pd.DataFrame,
    score_col: str,
    watch_thresholds: list[float],
    warning_thresholds: list[float],
    min_rain_values: list[float],
    events: dict[str, Any],
    persistence_windows: int,
    cooldown_minutes: float,
) -> list[dict[str, Any]]:
    rainfall_start = events["rainfall_start"]["time"]
    head_onset = events["approximate_head_scarp_onset"]["time"]
    rupture = events["rupture_zone_triggering"]["time"]
    peak = events["peak_rupture_zone_strain_rate"]["time"]
    rows = []
    for min_rain in min_rain_values:
        for watch in watch_thresholds:
            for warning in warning_thresholds:
                if warning <= watch:
                    continue
                replay, alerts = _alert_replay(
                    timeline,
                    score_col=score_col,
                    watch_threshold=watch,
                    warning_threshold=warning,
                    min_rain_6h_mm=min_rain,
                    persistence_windows=persistence_windows,
                    cooldown_minutes=cooldown_minutes,
                )
                first_watch = _first_alert(alerts, {"WATCH", "WARNING"})
                first_warning = _first_alert(alerts, {"WARNING"})
                first_watch_before_head = _first_alert(alerts, {"WATCH", "WARNING"}, before=head_onset)
                first_warning_before_rupture = _first_alert(alerts, {"WARNING"}, before=rupture)
                rows.append(
                    {
                        "method": method,
                        "watch_threshold": watch,
                        "warning_threshold": warning,
                        "min_rain_6h_mm": min_rain,
                        "n_alerts": int(len(alerts)),
                        "n_watch_alerts": int((alerts["severity"] == "WATCH").sum()) if not alerts.empty else 0,
                        "n_warning_alerts": int((alerts["severity"] == "WARNING").sum()) if not alerts.empty else 0,
                        "false_alerts_before_rainfall": int((alerts["timestamp"] < rainfall_start).sum()) if not alerts.empty else 0,
                        "first_watch_or_warning": None if first_watch is None else first_watch.isoformat(),
                        "first_warning": None if first_warning is None else first_warning.isoformat(),
                        "lead_hours_first_watch_to_head_scarp_onset": _lead_hours(head_onset, first_watch_before_head),
                        "lead_hours_first_warning_to_rupture": _lead_hours(rupture, first_warning_before_rupture),
                        "lead_hours_first_warning_to_peak": _lead_hours(peak, first_warning),
                        "time_under_watch_or_warning_hours": float(replay["state"].isin(["watch", "warning"]).sum() * 30.0 / 3600.0),
                        "time_under_warning_hours": float((replay["state"] == "warning").sum() * 30.0 / 3600.0),
                    }
                )
    return rows


def _best_operating_points(sensitivity: pd.DataFrame) -> pd.DataFrame:
    df = sensitivity.copy()
    df["has_warning_lead"] = df["lead_hours_first_warning_to_rupture"].fillna(-999.0) > 0
    df["objective"] = (
        df["lead_hours_first_warning_to_rupture"].fillna(-20.0)
        - 0.05 * df["time_under_warning_hours"].fillna(0.0)
        - 10.0 * df["false_alerts_before_rainfall"].fillna(0.0)
    )
    rows = []
    for method, group in df.groupby("method"):
        candidates = group[(group["false_alerts_before_rainfall"] == 0) & group["has_warning_lead"]]
        if candidates.empty:
            candidates = group[group["false_alerts_before_rainfall"] == group["false_alerts_before_rainfall"].min()]
        rows.append(candidates.sort_values("objective", ascending=False).iloc[0])
    return pd.DataFrame(rows).drop(columns=["has_warning_lead", "objective"])


def _calibration_bins(predictions: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    rows = []
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for (feature_set, model), group in predictions.groupby(["feature_set", "model"]):
        prob = group["probability"].to_numpy(dtype=float)
        target = group["target"].to_numpy(dtype=float)
        brier = float(np.mean((prob - target) ** 2))
        for idx in range(n_bins):
            left, right = bins[idx], bins[idx + 1]
            if idx == n_bins - 1:
                mask = (prob >= left) & (prob <= right)
            else:
                mask = (prob >= left) & (prob < right)
            if not np.any(mask):
                continue
            rows.append(
                {
                    "feature_set": feature_set,
                    "model": model,
                    "bin_left": left,
                    "bin_right": right,
                    "mean_predicted_probability": float(np.mean(prob[mask])),
                    "observed_positive_fraction": float(np.mean(target[mask])),
                    "count": int(np.sum(mask)),
                    "brier": brier,
                }
            )
    return pd.DataFrame(rows)


def _plot_sensitivity(sensitivity: pd.DataFrame, output: Path) -> None:
    selected_methods = [
        "baseline_das_rain",
        "ml_das_rain_logistic_regression",
        "ml_das_only_logistic_regression",
    ]
    display_names = {
        "baseline_das_rain": "Baseline\nDAS + rain",
        "ml_das_rain_logistic_regression": "ML\nDAS + rain LR",
        "ml_das_only_logistic_regression": "ML\nDAS-only LR",
    }
    plot_df = sensitivity[sensitivity["method"].isin(selected_methods)].copy()
    if plot_df.empty:
        return
    fig, axes = plt.subplots(1, len(selected_methods), figsize=(16, 4.8), sharey=True)
    if len(selected_methods) == 1:
        axes = [axes]
    for ax, method in zip(axes, selected_methods, strict=False):
        group = plot_df[plot_df["method"] == method]
        sc = ax.scatter(
            group["false_alerts_before_rainfall"],
            group["lead_hours_first_warning_to_rupture"],
            c=group["time_under_warning_hours"],
            s=45 + 8 * group["n_alerts"],
            cmap="viridis",
            alpha=0.8,
            edgecolor="black",
            linewidth=0.25,
        )
        ax.axhline(0, color="#991b1b", linestyle="--", linewidth=0.8)
        ax.set_title(display_names.get(method, method), fontsize=10)
        ax.set_xlabel("pre-rain false alerts")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("WARNING lead to rupture (h)")
    fig.subplots_adjust(right=0.88, wspace=0.25, top=0.82)
    cax = fig.add_axes([0.90, 0.18, 0.015, 0.62])
    fig.colorbar(sc, cax=cax, label="time under WARNING (h)")
    fig.suptitle("Hollin Hill Threshold Sensitivity", y=0.98)
    fig.savefig(output, dpi=180)


def _plot_calibration(calibration: pd.DataFrame, output: Path) -> None:
    if calibration.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    for (feature_set, model), group in calibration.groupby(["feature_set", "model"]):
        label = f"{feature_set}/{model}"
        ax.plot(
            group["mean_predicted_probability"],
            group["observed_positive_fraction"],
            marker="o",
            linewidth=1,
            label=label,
        )
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1, label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Held-out-section calibration")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=180)


@app.command()
def main(
    baseline_timeline: Path = typer.Option(
        Path("reports/metrics/hollin_hill_baseline_risk_timeline.csv"),
        "--baseline-timeline",
    ),
    ml_predictions: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ml_predictions.csv"),
        "--ml-predictions",
    ),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    sensitivity_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_threshold_sensitivity.csv"),
        "--sensitivity-output",
    ),
    operating_points_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_operating_points.csv"),
        "--operating-points-output",
    ),
    calibration_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ml_calibration.csv"),
        "--calibration-output",
    ),
    sensitivity_figure: Path = typer.Option(
        Path("reports/figures/hollin_hill_threshold_sensitivity.png"),
        "--sensitivity-figure",
    ),
    calibration_figure: Path = typer.Option(
        Path("reports/figures/hollin_hill_ml_calibration.png"),
        "--calibration-figure",
    ),
    split: str = typer.Option("test", "--split"),
    persistence_windows: int = typer.Option(5, "--persistence-windows"),
    cooldown_minutes: float = typer.Option(90.0, "--cooldown-minutes"),
) -> None:
    config = _load_config(phase_config)
    events = config["critical_events"]

    baseline = pd.read_csv(baseline_timeline, parse_dates=["window_end"]).sort_values("window_end")
    baseline["phase"] = _assign_phase(baseline["window_end"], config["phase_definitions"])
    rows = _evaluate_threshold_grid(
        method="baseline_das_rain",
        timeline=baseline,
        score_col="risk_score",
        watch_thresholds=[2.0, 2.5, 3.0, 3.5],
        warning_thresholds=[3.0, 3.5, 4.0, 4.5, 5.0],
        min_rain_values=[0.0, 0.5, 1.0],
        events=events,
        persistence_windows=persistence_windows,
        cooldown_minutes=cooldown_minutes,
    )

    predictions = pd.read_csv(ml_predictions, parse_dates=["window_start", "window_end"])
    predictions = predictions[predictions["split"] == split].copy()
    for (feature_set, model), group in predictions.groupby(["feature_set", "model"]):
        timeline = (
            group.groupby("window_end", as_index=False)
            .agg(
                probability=("probability", "max"),
                rain_6h_mm=("rain_6h_mm", "max"),
                phase=("phase", "first"),
                target=("target", "max"),
            )
            .sort_values("window_end")
        )
        rows.extend(
            _evaluate_threshold_grid(
                method=f"ml_{feature_set}_{model}",
                timeline=timeline,
                score_col="probability",
                watch_thresholds=[0.25, 0.35, 0.45, 0.55],
                warning_thresholds=[0.45, 0.55, 0.65, 0.75, 0.85],
                min_rain_values=[0.0, 0.5, 1.0],
                events=events,
                persistence_windows=persistence_windows,
                cooldown_minutes=cooldown_minutes,
            )
        )

    sensitivity = pd.DataFrame(rows)
    operating_points = _best_operating_points(sensitivity)
    calibration = _calibration_bins(predictions)

    for path in [
        sensitivity_output,
        operating_points_output,
        calibration_output,
        sensitivity_figure,
        calibration_figure,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)

    sensitivity.to_csv(sensitivity_output, index=False)
    operating_points.to_csv(operating_points_output, index=False)
    calibration.to_csv(calibration_output, index=False)
    _plot_sensitivity(sensitivity, sensitivity_figure)
    _plot_calibration(calibration, calibration_figure)

    print(f"Wrote threshold sensitivity: {sensitivity_output}")
    print(f"Wrote operating points: {operating_points_output}")
    print(f"Wrote calibration bins: {calibration_output}")
    print(f"Wrote sensitivity figure: {sensitivity_figure}")
    print(f"Wrote calibration figure: {calibration_figure}")
    print(
        operating_points[
            [
                "method",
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
