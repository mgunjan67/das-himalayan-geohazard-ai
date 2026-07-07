from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

app = typer.Typer()

RAIN_FEATURES = ["rainfall_mm_30min", "rain_1h_mm", "rain_6h_mm", "rain_24h_mm"]
CLOCK_FEATURES = ["hours_since_record_start", "hours_since_rain_start", "hours_to_rupture_anchor"]


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for event in config["critical_events"].values():
        event["time"] = pd.Timestamp(event["time"])
    return config


def _metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, prob)),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["average_precision"] = float(average_precision_score(y_true, prob))
    else:
        out["roc_auc"] = np.nan
        out["average_precision"] = np.nan
    return out


def _model(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ]
    )


def _alerts(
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
                "phase": row.phase,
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


def _warning_summary(
    predictions: pd.DataFrame,
    config: dict[str, Any],
    watch_threshold: float,
    warning_threshold: float,
    min_rain_6h_mm: float,
    split: str,
    persistence_windows: int,
    cooldown_minutes: float,
    sample_step_seconds: float,
) -> list[dict[str, Any]]:
    events = config["critical_events"]
    rainfall_start = events["rainfall_start"]["time"]
    head_onset = events["approximate_head_scarp_onset"]["time"]
    rupture = events["rupture_zone_triggering"]["time"]
    rows: list[dict[str, Any]] = []
    df = predictions[predictions["split"] == split].copy()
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
        replay, alerts = _alerts(
            timeline,
            watch_threshold=watch_threshold,
            warning_threshold=warning_threshold,
            min_rain_6h_mm=min_rain_6h_mm,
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
                "split": split,
                "watch_threshold": watch_threshold,
                "warning_threshold": warning_threshold,
                "min_rain_6h_mm": min_rain_6h_mm,
                "n_alerts": int(len(alerts)),
                "n_watch_alerts": int((alerts["severity"] == "WATCH").sum()) if not alerts.empty else 0,
                "n_warning_alerts": int((alerts["severity"] == "WARNING").sum()) if not alerts.empty else 0,
                "false_alerts_before_rainfall": int((alerts["timestamp"] < rainfall_start).sum()) if not alerts.empty else 0,
                "first_watch_or_warning": None if first_watch is None else first_watch.isoformat(),
                "first_warning": None if first_warning is None else first_warning.isoformat(),
                "lead_hours_first_watch_to_head_scarp_onset": _lead(head_onset, first_watch_before_head),
                "lead_hours_first_warning_to_rupture": _lead(rupture, first_warning_before_rupture),
                "time_under_watch_or_warning_hours": float(
                    replay["state"].isin(["watch", "warning"]).sum() * sample_step_seconds / 3600.0
                ),
                "time_under_warning_hours": float((replay["state"] == "warning").sum() * sample_step_seconds / 3600.0),
            }
        )
    return rows


def _select_thresholds(
    validation_predictions: pd.DataFrame,
    config: dict[str, Any],
    persistence_windows: int,
    cooldown_minutes: float,
    sample_step_seconds: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for watch in [0.15, 0.25, 0.35, 0.45, 0.55]:
        for warning in [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]:
            if warning <= watch:
                continue
            for min_rain in [0.0, 0.5, 1.0]:
                rows.extend(
                    _warning_summary(
                        validation_predictions,
                        config=config,
                        watch_threshold=watch,
                        warning_threshold=warning,
                        min_rain_6h_mm=min_rain,
                        split="validation",
                        persistence_windows=persistence_windows,
                        cooldown_minutes=cooldown_minutes,
                        sample_step_seconds=sample_step_seconds,
                    )
                )
    grid = pd.DataFrame(rows)
    grid["has_warning_lead"] = grid["lead_hours_first_warning_to_rupture"].fillna(-999.0) > 0
    grid["objective"] = (
        grid["lead_hours_first_warning_to_rupture"].fillna(-20.0)
        - 0.05 * grid["time_under_warning_hours"].fillna(0.0)
        - 10.0 * grid["false_alerts_before_rainfall"].fillna(0.0)
    )
    selected = []
    for (feature_set, model), group in grid.groupby(["feature_set", "model"]):
        candidates = group[(group["false_alerts_before_rainfall"] == 0) & group["has_warning_lead"]]
        if candidates.empty:
            candidates = group[group["false_alerts_before_rainfall"] == group["false_alerts_before_rainfall"].min()]
        selected.append(candidates.sort_values("objective", ascending=False).iloc[0])
    return pd.DataFrame(selected).drop(columns=["has_warning_lead", "objective"])


@app.command()
def main(
    metadata: Path = typer.Option(Path("data/processed/hollin_hill/sequence_windows_30min_metadata.csv"), "--metadata"),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    metrics_output: Path = typer.Option(Path("reports/metrics/hollin_hill_leakage_control_metrics.csv"), "--metrics-output"),
    predictions_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_leakage_control_predictions.csv"), "--predictions-output"
    ),
    warning_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_leakage_control_warning_comparison.csv"), "--warning-output"
    ),
    selected_threshold_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_leakage_control_selected_thresholds.csv"), "--selected-threshold-output"
    ),
    train_sections: str = typer.Option("1,2,3,4", "--train-sections"),
    validation_sections: str = typer.Option("5", "--validation-sections"),
    test_sections: str = typer.Option("6", "--test-sections"),
    random_seed: int = typer.Option(42, "--random-seed"),
    persistence_windows: int = typer.Option(2, "--persistence-windows"),
    cooldown_minutes: float = typer.Option(90.0, "--cooldown-minutes"),
    sample_step_seconds: float = typer.Option(300.0, "--sample-step-seconds"),
) -> None:
    config = _load_config(phase_config)
    df = pd.read_csv(metadata, parse_dates=["window_start", "window_end"])
    train_ids = {int(x.strip()) for x in train_sections.split(",") if x.strip()}
    val_ids = {int(x.strip()) for x in validation_sections.split(",") if x.strip()}
    test_ids = {int(x.strip()) for x in test_sections.split(",") if x.strip()}
    rain_start = config["critical_events"]["rainfall_start"]["time"]
    rupture = config["critical_events"]["rupture_zone_triggering"]["time"]
    record_start = df["window_end"].min()

    df["hours_since_record_start"] = (df["window_end"] - record_start).dt.total_seconds() / 3600.0
    df["hours_since_rain_start"] = (df["window_end"] - rain_start).dt.total_seconds() / 3600.0
    df["hours_to_rupture_anchor"] = (rupture - df["window_end"]).dt.total_seconds() / 3600.0
    df["split"] = "unused"
    df.loc[df["section"].isin(train_ids), "split"] = "train"
    df.loc[df["section"].isin(val_ids), "split"] = "validation"
    df.loc[df["section"].isin(test_ids), "split"] = "test"
    df = df[df["split"] != "unused"].copy()

    feature_sets = {
        "rainfall_only": RAIN_FEATURES,
        "event_clock_only": CLOCK_FEATURES,
        "rainfall_plus_event_clock": RAIN_FEATURES + CLOCK_FEATURES,
    }

    metrics_rows = []
    prediction_frames = []
    train = df[df["split"] == "train"]
    for feature_set, columns in feature_sets.items():
        model = _model(random_seed)
        model.fit(train[columns], train["target"].to_numpy())
        for split in ["validation", "test"]:
            split_df = df[df["split"] == split]
            prob = model.predict_proba(split_df[columns])[:, 1]
            y_true = split_df["target"].to_numpy()
            metrics_rows.append(
                {
                    "feature_set": feature_set,
                    "model": "logistic_regression_control",
                    "split": split,
                    "n_rows": int(len(split_df)),
                    "positive_fraction": float(np.mean(y_true)),
                    **_metrics(y_true, prob),
                }
            )
            pred = split_df[
                [
                    "section",
                    "window_start",
                    "window_end",
                    "phase",
                    "target",
                    "rain_6h_mm",
                    "saa_relative_max_displacement_eastern",
                    "saa_relative_max_displacement_western",
                ]
            ].copy()
            pred["feature_set"] = feature_set
            pred["model"] = "logistic_regression_control"
            pred["split"] = split
            pred["probability"] = prob
            prediction_frames.append(pred)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    selected = _select_thresholds(
        predictions[predictions["split"] == "validation"],
        config=config,
        persistence_windows=persistence_windows,
        cooldown_minutes=cooldown_minutes,
        sample_step_seconds=sample_step_seconds,
    )
    warning_rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        selected_predictions = predictions[
            (predictions["feature_set"] == row.feature_set) & (predictions["model"] == row.model)
        ]
        warning_rows.extend(
            _warning_summary(
                selected_predictions,
                config=config,
                watch_threshold=float(row.watch_threshold),
                warning_threshold=float(row.warning_threshold),
                min_rain_6h_mm=float(row.min_rain_6h_mm),
                split="test",
                persistence_windows=persistence_windows,
                cooldown_minutes=cooldown_minutes,
                sample_step_seconds=sample_step_seconds,
            )
        )
    warning = pd.DataFrame(warning_rows)
    warning = warning.merge(
        selected[["feature_set", "model", "watch_threshold", "warning_threshold", "min_rain_6h_mm"]],
        on=["feature_set", "model", "watch_threshold", "warning_threshold", "min_rain_6h_mm"],
        how="inner",
    )

    metrics = pd.DataFrame(metrics_rows)
    for path in [metrics_output, predictions_output, warning_output, selected_threshold_output]:
        path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_output, index=False)
    predictions.to_csv(predictions_output, index=False)
    warning.to_csv(warning_output, index=False)
    selected.to_csv(selected_threshold_output, index=False)

    print(f"Wrote leakage-control metrics: {metrics_output}")
    print(f"Wrote leakage-control predictions: {predictions_output}")
    print(f"Wrote leakage-control warning replay: {warning_output}")
    print(f"Wrote selected thresholds: {selected_threshold_output}")
    print(metrics[metrics["split"] == "test"].to_string(index=False))


if __name__ == "__main__":
    app()
