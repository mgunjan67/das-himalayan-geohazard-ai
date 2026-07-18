from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml

from das_geohazard.evaluation_audit import (
    LabelInterval,
    alert_episodes_time_aware,
    collapse_to_unique_timestamps,
    first_episode_start_at_or_after,
    persistent_states_time_aware,
    robust_center_scale,
)
from das_geohazard.hollin_hill import saa_sensor_velocity_between

app = typer.Typer(add_completion=False)

RAIN_COLUMNS = ["rainfall_mm_30min", "rain_1h_mm", "rain_6h_mm", "rain_24h_mm"]


def _read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else Path.cwd() / value


def _pre_rain_segments(hollin: dict[str, Any]) -> dict[str, pd.Timestamp]:
    configured = hollin.get("pre_rain_segments", {})
    calibration_start = pd.Timestamp(hollin["calibration_start"])
    calibration_end = pd.Timestamp(hollin["calibration_end"])
    segments = {
        "normalization_fit_start": pd.Timestamp(
            configured.get("normalization_fit_start", calibration_start)
        ),
        "normalization_fit_end": pd.Timestamp(
            configured.get("normalization_fit_end", calibration_end)
        ),
        "threshold_calibration_start": pd.Timestamp(
            configured.get("threshold_calibration_start", configured.get("normalization_fit_end", calibration_start))
        ),
        "threshold_calibration_end": pd.Timestamp(
            configured.get("threshold_calibration_end", calibration_end)
        ),
        "background_holdout_start": pd.Timestamp(
            configured.get("background_holdout_start", configured.get("threshold_calibration_end", calibration_end))
        ),
        "background_holdout_end": pd.Timestamp(
            configured.get("background_holdout_end", calibration_end)
        ),
    }
    rain_start = pd.Timestamp(hollin["rainfall_start"])
    ordered = [
        segments["normalization_fit_start"],
        segments["normalization_fit_end"],
        segments["threshold_calibration_start"],
        segments["threshold_calibration_end"],
        segments["background_holdout_start"],
        segments["background_holdout_end"],
        rain_start,
    ]
    if any(left > right for left, right in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("Pre-rain fit, threshold, and background segments must be ordered.")
    if segments["background_holdout_end"] > rain_start:
        raise ValueError("Background holdout cannot include rainfall or later data.")
    return segments


def _load_features(config: dict[str, Any]) -> pd.DataFrame:
    hollin = config["hollin_hill"]
    path = _project_path(hollin["feature_csv"])
    frame = pd.read_csv(path, parse_dates=["window_start", "window_end"])
    required = {
        "section",
        "window_start",
        "window_end",
        "valid_fraction",
        "rms",
        "p95_abs",
        *RAIN_COLUMNS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing Hollin feature columns: {sorted(missing)}")
    frame = frame[
        (frame["window_end"] >= pd.Timestamp(hollin["calibration_start"]))
        & (frame["window_end"] <= pd.Timestamp(hollin["record_end"]))
        & (frame["valid_fraction"] >= float(hollin["minimum_valid_fraction"]))
    ].copy()
    if frame.empty:
        raise ValueError("No Hollin feature rows remain after validity and time filtering.")
    if frame.duplicated(["section", "window_end"]).any():
        raise ValueError("Each Hollin section must contribute at most one row per score timestamp.")
    duration = (frame["window_end"] - frame["window_start"]).dt.total_seconds()
    expected = float(hollin["window_seconds"])
    if not duration.between(expected - 1.01, expected + 0.01).all():
        raise ValueError("Hollin score inputs are not trailing 60 s windows.")
    if (frame["window_start"] > frame["window_end"]).any():
        raise ValueError("A Hollin feature window uses data after its score timestamp.")
    for column in ("rms", "p95_abs"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if (frame[column].dropna() < 0).any():
            raise ValueError(f"Feature {column!r} must be non-negative.")
    return frame.sort_values(["window_end", "section"]).reset_index(drop=True)


def _build_slope_score(
    frame: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hollin = config["hollin_hill"]
    segments = _pre_rain_segments(hollin)
    calibration_start = segments["normalization_fit_start"]
    calibration_end = segments["normalization_fit_end"]
    work = frame.copy()
    normalization_rows: list[dict[str, object]] = []
    section_score_columns: list[str] = []
    for component in hollin["score_components"]:
        work[f"log_{component}"] = np.log10(np.clip(work[component].to_numpy(float), 1e-30, None))
    for section, index in work.groupby("section", sort=True).groups.items():
        section_mask = work.index.isin(index)
        calibration_mask = (
            section_mask
            & (work["window_end"] >= calibration_start)
            & (work["window_end"] < calibration_end)
        )
        if calibration_mask.sum() < 100:
            raise ValueError(f"Section {section} has insufficient pre-rain calibration rows.")
        z_names: list[str] = []
        for component in hollin["score_components"]:
            source = f"log_{component}"
            center, scale = robust_center_scale(work.loc[calibration_mask, source])
            target = f"z_{component}"
            work.loc[section_mask, target] = (work.loc[section_mask, source] - center) / scale
            z_names.append(target)
            normalization_rows.append(
                {
                    "section": int(section),
                    "component": component,
                    "transform": "log10_then_median_MAD",
                    "center": center,
                    "scale": scale,
                    "calibration_start": calibration_start,
                    "calibration_end_exclusive": calibration_end,
                    "calibration_role": "normalization_fit",
                    "maximum_calibration_input_time": work.loc[calibration_mask, "window_end"].max(),
                    "calibration_rows": int(calibration_mask.sum()),
                    "uses_post_rain_data": False,
                    "units": "dimensionless_robust_z",
                }
            )
        score_name = f"section_score_{int(section)}"
        work.loc[section_mask, score_name] = work.loc[section_mask, z_names].max(axis=1)
        section_score_columns.append(score_name)

    score_parts = []
    for section in sorted(work["section"].unique()):
        score_name = f"section_score_{int(section)}"
        part = work.loc[work["section"] == section, ["window_end", score_name]].copy()
        score_parts.append(part.set_index("window_end"))
    section_scores = pd.concat(score_parts, axis=1).sort_index()
    numeric_scores = section_scores.to_numpy(float)
    finite_count = np.isfinite(numeric_scores).sum(axis=1)
    ordered = np.sort(np.where(np.isfinite(numeric_scores), numeric_scores, -np.inf), axis=1)
    slope_score = np.where(finite_count >= 2, ordered[:, -2:].mean(axis=1), np.nan)

    invariants = collapse_to_unique_timestamps(
        work,
        timestamp_column="window_end",
        invariant_columns=RAIN_COLUMNS,
    ).set_index("window_end")
    timeline = section_scores.join(invariants[RAIN_COLUMNS], how="left")
    timeline.insert(0, "slope_score", slope_score)
    timeline = timeline.reset_index().rename(columns={"window_end": "timestamp"})
    timeline["score_available_sections"] = finite_count
    timeline["valid_section_ids"] = [
        "|".join(
            column.rsplit("_", 1)[-1]
            for column, valid in zip(section_scores.columns, row, strict=True)
            if bool(valid)
        )
        for row in np.isfinite(numeric_scores)
    ]
    timeline["complete_section_support"] = finite_count == len(section_score_columns)
    timeline["score_timestamp"] = timeline["timestamp"]
    timeline["latest_input_timestamp"] = timeline["timestamp"]
    timeline["estimand_label"] = "single_event_slope_state_at_timestamp"

    gaps = timeline["timestamp"].diff().dropna().dt.total_seconds()
    stride = float(hollin["stride_seconds"])
    if (gaps <= 0).any():
        raise ValueError("Hollin score timestamps must be strictly increasing.")
    timeline["contiguous_segment_id"] = (
        timeline["timestamp"].diff().dt.total_seconds().fillna(0) > stride + 0.01
    ).cumsum()
    if (timeline["latest_input_timestamp"] > timeline["score_timestamp"]).any():
        raise ValueError("A slope score uses future input data.")
    if timeline["slope_score"].isna().any():
        raise ValueError("Every Hollin score timestamp requires at least two valid cable sections.")
    return timeline, pd.DataFrame(normalization_rows)


def _label_intervals(config: dict[str, Any]) -> tuple[list[LabelInterval], pd.DataFrame]:
    label_config = config["hollin_hill"]["label_intervals"]
    source = label_config["source_notebook"]
    intervals: list[LabelInterval] = []
    rows: list[dict[str, object]] = []
    for name, spec in label_config.items():
        if name == "source_notebook":
            continue
        point = pd.Timestamp(spec["point"])
        uncertainty = float(spec["fallback_uncertainty_minutes"])
        start = point - pd.Timedelta(minutes=uncertainty)
        end = point + pd.Timedelta(minutes=uncertainty)
        interval = LabelInterval(
            name=name,
            start=start,
            end=end,
            provenance=str(spec["provenance"]),
            independence=str(spec["independence"]),
        )
        intervals.append(interval)
        rows.append(
            {
                "target_id": name,
                "interval_start": start,
                "point_anchor": point,
                "interval_end": end,
                "uncertainty_minutes_each_side": uncertainty,
                "label_provenance_class": "approximate_point_scenario_interval",
                "provenance": spec["provenance"],
                "independence": spec["independence"],
                "source_repository": source["repository"],
                "source_commit": source["commit"],
                "source_path": source["path"],
                "exact_bounds_recovered": bool(source["exact_sequence_bounds_recovered"]),
                "scenario_sensitivity_not_confidence_interval": True,
                "audit_note": source["audit_note"],
            }
        )
    provenance = pd.DataFrame(rows).sort_values("point_anchor").reset_index(drop=True)
    return intervals, provenance


def _first_consecutive(values: np.ndarray, timestamps: pd.DatetimeIndex, count: int) -> int | None:
    if count < 1:
        raise ValueError("Consecutive-sample count must be positive.")
    run = 0
    median_gap = np.median(np.diff(timestamps.asi8)) if len(timestamps) > 1 else 0
    for index, value in enumerate(values):
        if index > 0 and median_gap > 0:
            gap = timestamps.asi8[index] - timestamps.asi8[index - 1]
            if gap > 1.5 * median_gap:
                run = 0
        run = run + 1 if bool(value) else 0
        if run >= count:
            return index
    return None


def _shape_array_onsets(
    config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, LabelInterval], pd.DataFrame]:
    hollin = config["hollin_hill"]
    spec = hollin["shapearray"]
    calibration_start = pd.Timestamp(hollin["calibration_start"])
    calibration_end = pd.Timestamp(hollin["calibration_end"])
    rain_start = pd.Timestamp(hollin["rainfall_start"])
    record_end = pd.Timestamp(hollin["record_end"])
    sensor_velocity = saa_sensor_velocity_between(
        calibration_start,
        record_end,
        raw_dir=_project_path(hollin["raw_dir"]),
    )
    raw = (
        sensor_velocity.groupby(["timestamp", "lobe"], as_index=False)
        .agg(
            absolute_velocity_m_per_s=(
                "speed_m_per_s",
                lambda values: float(values.dropna().quantile(0.9))
                if values.notna().any()
                else np.nan,
            ),
            median_sensor_velocity_m_per_s=("speed_m_per_s", "median"),
            maximum_sensor_velocity_m_per_s=("speed_m_per_s", "max"),
            fixed_sensor_count=("sensor_id", "nunique"),
        )
        .sort_values(["timestamp", "lobe"])
    )
    velocity_frames: list[pd.DataFrame] = []
    onset_rows: list[dict[str, object]] = []
    candidate_intervals: dict[int, list[LabelInterval]] = {
        int(multiplier): [] for multiplier in spec["sensitivity_mad_multipliers"]
    }
    for lobe, group in raw.groupby("lobe", sort=True):
        part = group.sort_values("timestamp").copy()
        part["timestamp"] = pd.to_datetime(part["timestamp"])
        calibration = part[
            (part["timestamp"] >= calibration_start)
            & (part["timestamp"] < calibration_end)
        ]["absolute_velocity_m_per_s"]
        finite_calibration = calibration[np.isfinite(calibration.to_numpy(float))].to_numpy(float)
        if finite_calibration.size == 0:
            raise ValueError(f"ShapeArray {lobe} has no pre-rain velocity samples.")
        center = float(np.median(finite_calibration))
        scale = max(float(np.median(np.abs(finite_calibration - center))), 1e-12)
        part["pre_rain_velocity_median"] = center
        part["pre_rain_velocity_MAD"] = scale
        for multiplier_value in spec["sensitivity_mad_multipliers"]:
            multiplier = int(multiplier_value)
            threshold = center + multiplier * scale
            threshold_column = f"threshold_{multiplier}mad_m_per_s"
            exceed_column = f"exceeds_{multiplier}mad"
            part[threshold_column] = threshold
            part[exceed_column] = (
                (part["timestamp"] >= rain_start)
                & (part["absolute_velocity_m_per_s"] > threshold)
            )
            post = part[part["timestamp"] >= rain_start].reset_index(drop=True)
            confirmation_index = _first_consecutive(
                post[exceed_column].to_numpy(bool),
                pd.DatetimeIndex(post["timestamp"]),
                int(spec["consecutive_samples"]),
            )
            if confirmation_index is None:
                onset_rows.append(
                    {
                        "lobe": lobe,
                        "mad_multiplier": multiplier,
                        "threshold_m_per_s": threshold,
                        "onset_interval_start": pd.NaT,
                        "onset_time_first_exceedance": pd.NaT,
                        "confirmation_time": pd.NaT,
                        "detected": False,
                        "consecutive_samples": int(spec["consecutive_samples"]),
                        "calibration_start": calibration_start,
                        "calibration_end_exclusive": calibration_end,
                        "uses_post_rain_for_threshold": False,
                        "aggregation": "p90_of_fixed_sensor_vector_speeds",
                        "analysis": "primary",
                        "excluded_sensor": "",
                    }
                )
                continue
            first_exceedance_index = confirmation_index - int(spec["consecutive_samples"]) + 1
            interval_start_index = max(0, first_exceedance_index - 1)
            interval_start = pd.Timestamp(post.loc[interval_start_index, "timestamp"])
            onset_time = pd.Timestamp(post.loc[first_exceedance_index, "timestamp"])
            confirmation_time = pd.Timestamp(post.loc[confirmation_index, "timestamp"])
            onset_rows.append(
                {
                    "lobe": lobe,
                    "mad_multiplier": multiplier,
                    "threshold_m_per_s": threshold,
                    "onset_interval_start": interval_start,
                    "onset_time_first_exceedance": onset_time,
                    "confirmation_time": confirmation_time,
                    "detected": True,
                    "consecutive_samples": int(spec["consecutive_samples"]),
                    "calibration_start": calibration_start,
                    "calibration_end_exclusive": calibration_end,
                    "uses_post_rain_for_threshold": False,
                    "aggregation": "p90_of_fixed_sensor_vector_speeds",
                    "analysis": "primary",
                    "excluded_sensor": "",
                }
            )
            candidate_intervals[multiplier].append(
                LabelInterval(
                    name=f"shapearray_onset_{multiplier}mad_{lobe}",
                    start=interval_start,
                    end=confirmation_time,
                    provenance=f"ShapeArray {lobe} lobe absolute velocity",
                    independence="independent_of_das_score",
                )
            )

        # Leave-one-sensor-out checks use the primary 3-MAD rule and repeat the
        # complete aggregation and threshold calculation after each omission.
        primary_multiplier = int(spec["primary_mad_multiplier"])
        lobe_sensor = sensor_velocity[sensor_velocity["lobe"] == lobe].copy()
        for excluded_sensor in sorted(lobe_sensor["sensor_id"].astype(str).unique()):
            reduced = lobe_sensor[lobe_sensor["sensor_id"].astype(str) != excluded_sensor]
            reduced_series = (
                reduced.groupby("timestamp")["speed_m_per_s"]
                .quantile(0.9)
                .sort_index()
            )
            reduced_calibration = reduced_series[
                (reduced_series.index >= calibration_start)
                & (reduced_series.index < calibration_end)
            ].dropna()
            reduced_center = float(reduced_calibration.median())
            reduced_mad = max(
                float(np.median(np.abs(reduced_calibration.to_numpy(float) - reduced_center))),
                1e-12,
            )
            reduced_threshold = reduced_center + primary_multiplier * reduced_mad
            reduced_post = reduced_series[reduced_series.index >= rain_start]
            reduced_exceeds = reduced_post.to_numpy(float) > reduced_threshold
            confirmation_index = _first_consecutive(
                reduced_exceeds,
                pd.DatetimeIndex(reduced_post.index),
                int(spec["consecutive_samples"]),
            )
            first_time = pd.NaT
            confirmation_time = pd.NaT
            interval_start = pd.NaT
            if confirmation_index is not None:
                first_index = confirmation_index - int(spec["consecutive_samples"]) + 1
                first_time = pd.Timestamp(reduced_post.index[first_index])
                confirmation_time = pd.Timestamp(reduced_post.index[confirmation_index])
                interval_start = pd.Timestamp(reduced_post.index[max(0, first_index - 1)])
            onset_rows.append(
                {
                    "lobe": lobe,
                    "mad_multiplier": primary_multiplier,
                    "threshold_m_per_s": reduced_threshold,
                    "onset_interval_start": interval_start,
                    "onset_time_first_exceedance": first_time,
                    "confirmation_time": confirmation_time,
                    "detected": confirmation_index is not None,
                    "consecutive_samples": int(spec["consecutive_samples"]),
                    "calibration_start": calibration_start,
                    "calibration_end_exclusive": calibration_end,
                    "uses_post_rain_for_threshold": False,
                    "aggregation": "p90_of_fixed_sensor_vector_speeds",
                    "analysis": "leave_one_sensor_out",
                    "excluded_sensor": excluded_sensor,
                }
            )
        velocity_frames.append(part)
    onset_frame = pd.DataFrame(onset_rows)
    onset_frame["selected_earliest_lobe"] = False
    primary_intervals: dict[int, LabelInterval] = {}
    for multiplier, values in candidate_intervals.items():
        if not values:
            continue
        earliest = min(values, key=lambda item: item.end)
        primary_intervals[multiplier] = LabelInterval(
            name=f"shapearray_onset_{multiplier}mad",
            start=earliest.start,
            end=earliest.end,
            provenance=earliest.provenance,
            independence="independent_of_das_score",
        )
        onset_frame.loc[
            (onset_frame["mad_multiplier"] == multiplier)
            & (onset_frame["analysis"] == "primary")
            & (onset_frame["lobe"].astype(str).str.contains(earliest.provenance.split()[1])),
            "selected_earliest_lobe",
        ] = True
    velocity = pd.concat(velocity_frames, ignore_index=True).sort_values(["timestamp", "lobe"])
    return velocity, onset_frame, primary_intervals, sensor_velocity


def _episode_records(
    timeline: pd.DataFrame,
    states: np.ndarray,
    *,
    stride_seconds: float,
    operating_point: str,
    persistence_steps: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for level, mask, state_value in (
        ("watch_or_higher", states >= 1, 1),
        ("high_alert", states >= 2, 2),
    ):
        level_states = np.where(mask, state_value, 0)
        episodes = alert_episodes_time_aware(
            timeline["timestamp"],
            level_states,
            sample_step_seconds=stride_seconds,
            max_gap_seconds=stride_seconds + 0.01,
        )
        episodes["level"] = level
        declaration_delay = (persistence_steps - 1) * stride_seconds
        episodes["run_onset"] = pd.to_datetime(episodes["start"]) - pd.Timedelta(
            seconds=declaration_delay
        )
        episodes["declaration_time"] = pd.to_datetime(episodes["start"])
        episodes["persistence_steps"] = persistence_steps
        episodes["declaration_delay_seconds"] = declaration_delay
        episodes["operational_state_begins_at_declaration"] = True
        episodes["operating_point"] = operating_point
        episodes["estimand_label"] = "single_record_alert_burden"
        frames.append(episodes)
    return pd.concat(frames, ignore_index=True)


def _pre_onset_burden_hours(
    active: np.ndarray,
    timeline: pd.DataFrame,
    *,
    monitoring_start: pd.Timestamp,
    onset: pd.Timestamp,
    stride_seconds: float,
) -> float:
    mask = (
        (timeline["timestamp"] >= monitoring_start)
        & (timeline["timestamp"] < onset)
    ).to_numpy()
    return float((active & mask).sum() * stride_seconds / 3600.0)


def _pre_onset_episode_active_at(
    episodes: pd.DataFrame,
    onset: pd.Timestamp,
    *,
    stride_seconds: float,
) -> bool:
    if episodes.empty:
        return False
    starts = pd.to_datetime(episodes["start"])
    ends_exclusive = pd.to_datetime(episodes["end"]) + pd.Timedelta(
        seconds=stride_seconds
    )
    return bool(((starts < onset) & (ends_exclusive > onset)).any())


def _latency_hours(detection: pd.Timestamp | pd.NaT, onset: pd.Timestamp) -> float:
    if pd.isna(detection):
        return np.nan
    return (pd.Timestamp(detection) - pd.Timestamp(onset)).total_seconds() / 3600.0


def _scenario_times(
    interval: LabelInterval, provenance: pd.DataFrame | None = None
) -> dict[str, pd.Timestamp]:
    if provenance is not None:
        match = provenance[provenance["target_id"] == interval.name]
        if not match.empty:
            point = pd.Timestamp(match.iloc[0]["point_anchor"])
        else:
            point = interval.start + (interval.end - interval.start) / 2
    else:
        point = interval.start + (interval.end - interval.start) / 2
    return {"interval_start": interval.start, "point_anchor": point, "interval_end": interval.end}


def _alert_burden(
    active: np.ndarray,
    timeline: pd.DataFrame,
    start: pd.Timestamp,
    stride_seconds: float,
) -> tuple[float, float, int]:
    monitored = timeline["timestamp"] >= start
    steps = int((active & monitored.to_numpy()).sum())
    available = int(monitored.sum())
    hours = steps * stride_seconds / 3600.0
    occupancy = steps / available if available else np.nan
    return hours, occupancy, available


def _availability_summaries(
    timeline: pd.DataFrame,
    intervals: list[LabelInterval],
    provenance: pd.DataFrame,
    saa_intervals: dict[int, LabelInterval],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hollin = config["hollin_hill"]
    rain_start = pd.Timestamp(hollin["rainfall_start"])
    section_columns = [column for column in timeline.columns if column.startswith("section_score_")]
    timestamp_rows = timeline[
        [
            "timestamp",
            "score_available_sections",
            "valid_section_ids",
            "complete_section_support",
            "contiguous_segment_id",
        ]
    ].copy()
    timestamp_rows["system_state"] = np.where(
        timestamp_rows["score_available_sections"] >= 2,
        "monitored",
        "insufficient_sections",
    )

    rows: list[dict[str, object]] = []
    target_intervals = list(intervals)
    primary_multiplier = int(hollin["shapearray"]["primary_mad_multiplier"])
    if primary_multiplier in saa_intervals:
        target_intervals.append(saa_intervals[primary_multiplier])

    def add_support_row(label: str, start: pd.Timestamp, end: pd.Timestamp) -> None:
        mask = (timeline["timestamp"] >= start) & (timeline["timestamp"] < end)
        values = timeline.loc[mask, "score_available_sections"].to_numpy(float)
        rows.append(
            {
                "support_window": label,
                "window_start": start,
                "window_end_exclusive": end,
                "monitored_timestamps": int(mask.sum()),
                "min_valid_sections": float(np.nanmin(values)) if values.size else np.nan,
                "median_valid_sections": float(np.nanmedian(values)) if values.size else np.nan,
                "max_valid_sections": float(np.nanmax(values)) if values.size else np.nan,
                "complete_section_fraction": float(
                    timeline.loc[mask, "complete_section_support"].mean()
                )
                if mask.any()
                else np.nan,
                "distinct_valid_section_sets": int(
                    timeline.loc[mask, "valid_section_ids"].nunique(dropna=False)
                )
                if mask.any()
                else 0,
                "sections_considered": len(section_columns),
            }
        )

    add_support_row("normalization_fit", pd.Timestamp(hollin["pre_rain_segments"]["normalization_fit_start"]), pd.Timestamp(hollin["pre_rain_segments"]["normalization_fit_end"]))
    add_support_row("threshold_calibration", pd.Timestamp(hollin["pre_rain_segments"]["threshold_calibration_start"]), pd.Timestamp(hollin["pre_rain_segments"]["threshold_calibration_end"]))
    add_support_row("background_holdout", pd.Timestamp(hollin["pre_rain_segments"]["background_holdout_start"]), pd.Timestamp(hollin["pre_rain_segments"]["background_holdout_end"]))
    add_support_row("post_rain_replay", rain_start, pd.Timestamp(hollin["record_end"]))
    for interval in target_intervals:
        scenarios = _scenario_times(interval, provenance)
        add_support_row(f"{interval.name}:interval", interval.start, interval.end)
        for scenario_name, onset in scenarios.items():
            for horizon in hollin["horizon_hours"]:
                add_support_row(
                    f"{interval.name}:{scenario_name}:pre_{float(horizon):g}h",
                    onset - pd.Timedelta(hours=float(horizon)),
                    onset,
                )

    return timestamp_rows, pd.DataFrame(rows)


def _score_variant_metrics(
    name: str,
    score: np.ndarray,
    timestamps: pd.Series,
    calibration_mask: np.ndarray,
    valid_mask: np.ndarray,
    rupture_point: pd.Timestamp,
    config: dict[str, Any],
) -> dict[str, object]:
    hollin = config["hollin_hill"]
    fixed = hollin["fixed_operating_point"]
    stride = float(hollin["stride_seconds"])
    rain_start = pd.Timestamp(hollin["rainfall_start"])
    usable = np.isfinite(score) & valid_mask
    fit_mask = calibration_mask & usable
    if fit_mask.sum() < 25:
        return {
            "variant": name,
            "usable_timestamps": int(usable.sum()),
            "threshold_rows": int(fit_mask.sum()),
            "status": "insufficient_threshold_support",
        }
    watch = float(np.quantile(score[fit_mask], float(fixed["watch_quantile"])))
    high = float(np.quantile(score[fit_mask], float(fixed["high_alert_quantile"])))
    score_for_state = np.where(usable, score, np.nan)
    states = persistent_states_time_aware(
        timestamps,
        score_for_state,
        watch_threshold=watch,
        high_threshold=high,
        persistence_steps=int(fixed["persistence_steps"]),
        max_gap_seconds=stride + 0.01,
    )
    states[~usable] = 0
    watch_active = states >= 1
    high_active = states >= 2
    post_mask = (pd.to_datetime(timestamps) >= rain_start).to_numpy() & usable
    horizon_mask = (
        (pd.to_datetime(timestamps) >= rupture_point - pd.Timedelta(hours=6))
        & (pd.to_datetime(timestamps) < rupture_point)
        & usable
    ).to_numpy()
    return {
        "variant": name,
        "usable_timestamps": int(usable.sum()),
        "threshold_rows": int(fit_mask.sum()),
        "watch_threshold": watch,
        "high_threshold": high,
        "post_rain_watch_burden_hours": float(watch_active[post_mask].sum() * stride / 3600.0),
        "post_rain_high_burden_hours": float(high_active[post_mask].sum() * stride / 3600.0),
        "rupture_point_6h_watch_occupancy": float(watch_active[horizon_mask].mean())
        if horizon_mask.any()
        else np.nan,
        "rupture_point_6h_high_occupancy": float(high_active[horizon_mask].mean())
        if horizon_mask.any()
        else np.nan,
        "status": "computed",
    }


def _top_two_availability_sensitivity(
    timeline: pd.DataFrame,
    calibration_mask: pd.Series,
    intervals: list[LabelInterval],
    provenance: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    rupture = next(item for item in intervals if item.name == "rupture_zone_triggering")
    rupture_point = _scenario_times(rupture, provenance)["point_anchor"]
    section_columns = [column for column in timeline.columns if column.startswith("section_score_")]
    section_scores = timeline[section_columns].to_numpy(float)
    finite = np.isfinite(section_scores)
    complete_sections = finite.all(axis=0)
    rows = [
        _score_variant_metrics(
            "reported_top_two_available_sections",
            timeline["slope_score"].to_numpy(float),
            timeline["timestamp"],
            calibration_mask.to_numpy(),
            np.ones(len(timeline), dtype=bool),
            rupture_point,
            config,
        )
    ]
    if complete_sections.sum() >= 2:
        subset_scores = section_scores[:, complete_sections]
        ordered = np.sort(np.where(np.isfinite(subset_scores), subset_scores, -np.inf), axis=1)
        subset_top_two = ordered[:, -2:].mean(axis=1)
        rows.append(
            _score_variant_metrics(
                "fixed_complete_section_subset",
                subset_top_two,
                timeline["timestamp"],
                calibration_mask.to_numpy(),
                np.isfinite(subset_top_two),
                rupture_point,
                config,
            )
        )
    else:
        rows.append(
            {
                "variant": "fixed_complete_section_subset",
                "usable_timestamps": 0,
                "threshold_rows": 0,
                "status": "fewer_than_two_sections_have_complete_support",
            }
        )
    rows.append(
        _score_variant_metrics(
            "require_at_least_five_sections",
            timeline["slope_score"].to_numpy(float),
            timeline["timestamp"],
            calibration_mask.to_numpy(),
            timeline["score_available_sections"].to_numpy(int) >= 5,
            rupture_point,
            config,
        )
    )
    rows.append(
        {
            "variant": "conditional_null_by_valid_section_count",
            "usable_timestamps": int(len(timeline)),
            "threshold_rows": int(calibration_mask.sum()),
            "distinct_valid_section_counts": int(timeline["score_available_sections"].nunique()),
            "min_valid_sections": int(timeline["score_available_sections"].min()),
            "max_valid_sections": int(timeline["score_available_sections"].max()),
            "status": "identical_to_reported_when_valid_section_count_is_constant"
            if timeline["score_available_sections"].nunique() == 1
            else "requires_per_count_thresholds_for_operational_use",
        }
    )
    return pd.DataFrame(rows)


def _fixed_outcomes(
    timeline: pd.DataFrame,
    states: np.ndarray,
    episodes: pd.DataFrame,
    intervals: list[LabelInterval],
    provenance: pd.DataFrame,
    saa_intervals: dict[int, LabelInterval],
    thresholds: dict[str, float],
    config: dict[str, Any],
) -> pd.DataFrame:
    hollin = config["hollin_hill"]
    rain_start = pd.Timestamp(hollin["rainfall_start"])
    stride = float(hollin["stride_seconds"])
    target_intervals = list(intervals)
    primary_multiplier = int(hollin["shapearray"]["primary_mad_multiplier"])
    if primary_multiplier in saa_intervals:
        target_intervals.append(saa_intervals[primary_multiplier])
    rows: list[dict[str, object]] = []
    for level, active, quantile, threshold in (
        ("watch_or_higher", states >= 1, float(hollin["fixed_operating_point"]["watch_quantile"]), thresholds["watch"]),
        ("high_alert", states >= 2, float(hollin["fixed_operating_point"]["high_alert_quantile"]), thresholds["high"]),
    ):
        burden_hours, occupancy, available_steps = _alert_burden(
            active, timeline, rain_start, stride
        )
        level_episodes = episodes[episodes["level"] == level].copy()
        relevant_episodes = level_episodes[level_episodes["end"] >= rain_start]
        for interval in target_intervals:
            scenarios = _scenario_times(interval, provenance)
            detections = {
                name: first_episode_start_at_or_after(level_episodes, onset)
                for name, onset in scenarios.items()
            }
            latencies = {
                name: _latency_hours(detections[name], onset)
                for name, onset in scenarios.items()
            }
            pre_onset_burden = {
                name: _pre_onset_burden_hours(
                    active,
                    timeline,
                    monitoring_start=rain_start,
                    onset=onset,
                    stride_seconds=stride,
                )
                for name, onset in scenarios.items()
            }
            pre_onset_active = {
                name: _pre_onset_episode_active_at(
                    level_episodes,
                    onset,
                    stride_seconds=stride,
                )
                for name, onset in scenarios.items()
            }
            finite_latencies = [value for value in latencies.values() if np.isfinite(value)]
            rows.append(
                {
                    "task": "onset_detection",
                    "estimand_label": "first_new_persisted_alert_episode_start_at_or_after_onset_single_event",
                    "target": interval.name,
                    "target_provenance": interval.provenance,
                    "target_independence": interval.independence,
                    "level": level,
                    "threshold_quantile": quantile,
                    "threshold_value": threshold,
                    "persistence_steps": int(hollin["fixed_operating_point"]["persistence_steps"]),
                    "persistence_declaration_delay_seconds": (
                        int(hollin["fixed_operating_point"]["persistence_steps"]) - 1
                    )
                    * stride,
                    "detection_time_semantics": "persistence_declaration_time_not_run_onset",
                    "operational_state_uses_declaration_time": True,
                    "window_seconds": int(hollin["window_seconds"]),
                    "stride_seconds": int(hollin["stride_seconds"]),
                    "monitored_steps_after_rain": available_steps,
                    "alert_burden_hours_after_rain": burden_hours,
                    "alert_occupancy_after_rain": occupancy,
                    "alert_episode_count_after_rain": int(len(relevant_episodes)),
                    "detection_if_interval_start": detections["interval_start"],
                    "detection_if_point_anchor": detections["point_anchor"],
                    "detection_if_interval_end": detections["interval_end"],
                    "latency_if_interval_start_h": latencies["interval_start"],
                    "latency_if_point_anchor_h": latencies["point_anchor"],
                    "latency_if_interval_end_h": latencies["interval_end"],
                    "latency_scenario_min_h": min(finite_latencies) if finite_latencies else np.nan,
                    "latency_scenario_max_h": max(finite_latencies) if finite_latencies else np.nan,
                    "pre_onset_alert_burden_if_interval_start_h": pre_onset_burden[
                        "interval_start"
                    ],
                    "pre_onset_alert_burden_if_point_anchor_h": pre_onset_burden[
                        "point_anchor"
                    ],
                    "pre_onset_alert_burden_if_interval_end_h": pre_onset_burden[
                        "interval_end"
                    ],
                    "pre_onset_episode_active_if_interval_start": pre_onset_active[
                        "interval_start"
                    ],
                    "pre_onset_episode_active_if_point_anchor": pre_onset_active[
                        "point_anchor"
                    ],
                    "pre_onset_episode_active_if_interval_end": pre_onset_active[
                        "interval_end"
                    ],
                    "horizon_hours": np.nan,
                    "horizon_occupancy_scenario_min": np.nan,
                    "horizon_occupancy_point_anchor": np.nan,
                    "horizon_occupancy_scenario_max": np.nan,
                    "pre_onset_alert_counted_as_detection": False,
                    "claim_scope": "retrospective_single_event_description",
                }
            )

        rupture = next(item for item in intervals if item.name == "rupture_zone_triggering")
        rupture_scenarios = _scenario_times(rupture, provenance)
        rupture_grid = pd.date_range(
            rupture.start,
            rupture.end,
            freq=pd.Timedelta(seconds=stride),
            inclusive="both",
        )
        for horizon in hollin["horizon_hours"]:
            scenario_occupancy: dict[str, float] = {}
            for scenario_name, onset in rupture_scenarios.items():
                mask = (
                    (timeline["timestamp"] >= onset - pd.Timedelta(hours=float(horizon)))
                    & (timeline["timestamp"] < onset)
                ).to_numpy()
                scenario_occupancy[scenario_name] = float(active[mask].mean()) if mask.any() else np.nan
            grid_occupancy: list[float] = []
            for onset in rupture_grid:
                mask = (
                    (timeline["timestamp"] >= onset - pd.Timedelta(hours=float(horizon)))
                    & (timeline["timestamp"] < onset)
                ).to_numpy()
                if mask.any():
                    grid_occupancy.append(float(active[mask].mean()))
            finite = [value for value in grid_occupancy if np.isfinite(value)]
            nonzero_fraction = (
                float(np.mean(np.asarray(finite) > 0.0)) if finite else np.nan
            )
            rows.append(
                {
                    "task": "rupture_horizon_occupancy",
                    "estimand_label": "alert_state_occupancy_in_fixed_pre_rupture_horizon_single_event",
                    "target": rupture.name,
                    "target_provenance": rupture.provenance,
                    "target_independence": rupture.independence,
                    "level": level,
                    "threshold_quantile": quantile,
                    "threshold_value": threshold,
                    "persistence_steps": int(hollin["fixed_operating_point"]["persistence_steps"]),
                    "window_seconds": int(hollin["window_seconds"]),
                    "stride_seconds": int(hollin["stride_seconds"]),
                    "monitored_steps_after_rain": available_steps,
                    "alert_burden_hours_after_rain": burden_hours,
                    "alert_occupancy_after_rain": occupancy,
                    "alert_episode_count_after_rain": int(len(relevant_episodes)),
                    "detection_if_interval_start": pd.NaT,
                    "detection_if_point_anchor": pd.NaT,
                    "detection_if_interval_end": pd.NaT,
                    "latency_if_interval_start_h": np.nan,
                    "latency_if_point_anchor_h": np.nan,
                    "latency_if_interval_end_h": np.nan,
                    "latency_scenario_min_h": np.nan,
                    "latency_scenario_max_h": np.nan,
                    "pre_onset_alert_burden_if_interval_start_h": np.nan,
                    "pre_onset_alert_burden_if_point_anchor_h": np.nan,
                    "pre_onset_alert_burden_if_interval_end_h": np.nan,
                    "pre_onset_episode_active_if_interval_start": False,
                    "pre_onset_episode_active_if_point_anchor": False,
                    "pre_onset_episode_active_if_interval_end": False,
                    "horizon_hours": float(horizon),
                    "horizon_occupancy_scenario_min": min(finite) if finite else np.nan,
                    "horizon_occupancy_point_anchor": scenario_occupancy["point_anchor"],
                    "horizon_occupancy_scenario_max": max(finite) if finite else np.nan,
                    "horizon_scenarios_evaluated": int(len(finite)),
                    "horizon_scenarios_with_nonzero_occupancy_fraction": nonzero_fraction,
                    "horizon_occupancy_guaranteed_nonzero": bool(finite and min(finite) > 0.0),
                    "horizon_occupancy_possible_nonzero": bool(finite and max(finite) > 0.0),
                    "pre_onset_alert_counted_as_detection": False,
                    "claim_scope": "retrospective_single_event_description",
                }
            )
    return pd.DataFrame(rows)


def _pareto_surface(
    timeline: pd.DataFrame,
    calibration_mask: pd.Series,
    intervals: list[LabelInterval],
    provenance: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    hollin = config["hollin_hill"]
    rain_start = pd.Timestamp(hollin["rainfall_start"])
    stride = float(hollin["stride_seconds"])
    head = next(item for item in intervals if item.name == "head_scarp_onset")
    rupture = next(item for item in intervals if item.name == "rupture_zone_triggering")
    head_scenarios = _scenario_times(head, provenance)
    rupture_scenarios = _scenario_times(rupture, provenance)
    score = timeline["slope_score"].to_numpy(float)
    rows: list[dict[str, object]] = []
    for quantile_value in hollin["pareto_quantiles"]:
        quantile = float(quantile_value)
        threshold = float(np.quantile(score[calibration_mask.to_numpy()], quantile))
        for persistence_value in hollin["pareto_persistence_steps"]:
            persistence = int(persistence_value)
            states = persistent_states_time_aware(
                timeline["timestamp"],
                score,
                watch_threshold=threshold,
                high_threshold=threshold,
                persistence_steps=persistence,
                max_gap_seconds=stride + 0.01,
            )
            active = states >= 2
            burden_hours, occupancy, available_steps = _alert_burden(
                active, timeline, rain_start, stride
            )
            calibration_hours = (
                (active & calibration_mask.to_numpy()).sum() * stride / 3600.0
            )
            episodes = alert_episodes_time_aware(
                timeline["timestamp"],
                np.where(active, 2, 0),
                sample_step_seconds=stride,
                max_gap_seconds=stride + 0.01,
            )
            post_episode_count = int((episodes["end"] >= rain_start).sum())
            record: dict[str, object] = {
                "estimand_label": "threshold_persistence_burden_latency_surface_single_event",
                "threshold_quantile": quantile,
                "threshold_value": threshold,
                "persistence_steps": persistence,
                "persistence_declaration_delay_seconds": (persistence - 1) * stride,
                "detection_time_semantics": "persistence_declaration_time_not_run_onset",
                "calibration_alert_hours": calibration_hours,
                "post_rain_alert_burden_hours": burden_hours,
                "post_rain_alert_occupancy": occupancy,
                "post_rain_monitored_steps": available_steps,
                "post_rain_alert_episodes": post_episode_count,
                "selected_using_rupture_timing": False,
            }
            for prefix, scenarios in (("head_scarp", head_scenarios), ("rupture", rupture_scenarios)):
                values = []
                for scenario_name, onset in scenarios.items():
                    detection = first_episode_start_at_or_after(episodes, onset)
                    latency = _latency_hours(detection, onset)
                    record[f"{prefix}_{scenario_name}_detection"] = detection
                    record[f"{prefix}_{scenario_name}_latency_h"] = latency
                    record[f"{prefix}_{scenario_name}_pre_onset_alert_burden_h"] = (
                        _pre_onset_burden_hours(
                            active,
                            timeline,
                            monitoring_start=rain_start,
                            onset=onset,
                            stride_seconds=stride,
                        )
                    )
                    record[f"{prefix}_{scenario_name}_pre_onset_episode_active"] = (
                        _pre_onset_episode_active_at(
                            episodes,
                            onset,
                            stride_seconds=stride,
                        )
                    )
                    if np.isfinite(latency):
                        values.append(latency)
                record[f"{prefix}_latency_scenario_min_h"] = min(values) if values else np.nan
                record[f"{prefix}_latency_scenario_max_h"] = max(values) if values else np.nan
            onset = rupture_scenarios["point_anchor"]
            horizon_mask = (
                (timeline["timestamp"] >= onset - pd.Timedelta(hours=6))
                & (timeline["timestamp"] < onset)
            ).to_numpy()
            record["rupture_6h_horizon_occupancy"] = (
                float(active[horizon_mask].mean()) if horizon_mask.any() else np.nan
            )
            rows.append(record)
    return pd.DataFrame(rows)


def _continuous_interval_sensitivity(
    timeline: pd.DataFrame,
    episodes: pd.DataFrame,
    intervals: list[LabelInterval],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every possible onset time at the score stride within each interval."""

    stride = float(config["hollin_hill"]["stride_seconds"])
    rows: list[dict[str, object]] = []
    relation_rows: list[dict[str, object]] = []
    for interval in intervals:
        for level, source_level in (("lower_exceedance", "watch_or_higher"), ("upper_exceedance", "high_alert")):
            level_episodes = episodes[episodes["level"] == source_level].copy()
            for _, episode in level_episodes.iterrows():
                start = pd.Timestamp(episode["start"])
                relation = (
                    "definitely_before"
                    if start < interval.start
                    else "timing_ambiguous"
                    if start <= interval.end
                    else "definitely_after"
                )
                relation_rows.append(
                    {
                        "target": interval.name,
                        "level": level,
                        "episode_id": int(episode["episode_id"]),
                        "episode_start": start,
                        "episode_end": pd.Timestamp(episode["end"]),
                        "relation_to_target_interval": relation,
                    }
                )
            onset_grid = pd.date_range(
                interval.start,
                interval.end,
                freq=pd.Timedelta(seconds=stride),
                inclusive="both",
            )
            for onset in onset_grid:
                active = level_episodes[
                    (level_episodes["start"] < onset)
                    & (level_episodes["end"] + pd.Timedelta(seconds=stride) > onset)
                ]
                future = level_episodes[level_episodes["start"] >= onset]
                next_start = pd.Timestamp(future.iloc[0]["start"]) if len(future) else pd.NaT
                active_start = pd.Timestamp(active.iloc[-1]["start"]) if len(active) else pd.NaT
                rows.append(
                    {
                        "target": interval.name,
                        "target_provenance": interval.provenance,
                        "level": level,
                        "possible_onset_time": onset,
                        "alert_active_at_onset": bool(len(active)),
                        "active_episode_start": active_start,
                        "pre_existing_burden_hours": (
                            (onset - active_start).total_seconds() / 3600.0
                            if len(active)
                            else 0.0
                        ),
                        "next_new_episode_start": next_start,
                        "next_new_episode_latency_hours": (
                            (next_start - onset).total_seconds() / 3600.0
                            if not pd.isna(next_start)
                            else np.nan
                        ),
                        "pre_existing_alert_counted_as_detection": False,
                        "scenario_grid_not_probability_distribution": True,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(relation_rows)


def _interval_state_summary(continuous: pd.DataFrame) -> pd.DataFrame:
    """Summarize contiguous onset scenarios without collapsing timing jumps."""

    rows: list[dict[str, object]] = []
    for (target, level), group in continuous.groupby(["target", "level"], sort=True):
        ordered = group.sort_values("possible_onset_time").reset_index(drop=True).copy()
        next_key = pd.to_datetime(ordered["next_new_episode_start"], errors="coerce").astype(str)
        active_key = pd.to_datetime(ordered["active_episode_start"], errors="coerce").astype(str)
        state_key = (
            ordered["alert_active_at_onset"].astype(str)
            + "|"
            + next_key
            + "|"
            + active_key
        )
        ordered["state_segment"] = state_key.ne(state_key.shift()).cumsum()
        for segment_id, segment in ordered.groupby("state_segment", sort=True):
            active = bool(segment["alert_active_at_onset"].iloc[0])
            latency = pd.to_numeric(
                segment["next_new_episode_latency_hours"], errors="coerce"
            ).dropna()
            burden = pd.to_numeric(
                segment["pre_existing_burden_hours"], errors="coerce"
            ).dropna()
            rows.append(
                {
                    "target": target,
                    "level": level,
                    "state_segment": int(segment_id),
                    "onset_scenario_start": segment["possible_onset_time"].min(),
                    "onset_scenario_end": segment["possible_onset_time"].max(),
                    "onset_scenarios": int(len(segment)),
                    "timing_state": (
                        "pre_existing_episode_at_onset"
                        if active
                        else "awaiting_new_episode"
                    ),
                    "alert_active_at_onset": active,
                    "active_episode_start": pd.to_datetime(
                        segment["active_episode_start"], errors="coerce"
                    ).dropna().min(),
                    "next_new_episode_start": pd.to_datetime(
                        segment["next_new_episode_start"], errors="coerce"
                    ).dropna().min(),
                    "next_new_episode_latency_min_h": float(latency.min())
                    if len(latency)
                    else np.nan,
                    "next_new_episode_latency_max_h": float(latency.max())
                    if len(latency)
                    else np.nan,
                    "pre_existing_burden_min_h": float(burden.min())
                    if len(burden)
                    else np.nan,
                    "pre_existing_burden_max_h": float(burden.max())
                    if len(burden)
                    else np.nan,
                    "pre_existing_episode_counted_as_detection": False,
                    "scenario_segments_are_not_probability_intervals": True,
                }
            )
    return pd.DataFrame(rows)


def _effective_sample_size(
    values: np.ndarray,
    timestamps: pd.DatetimeIndex,
    *,
    expected_stride_seconds: float,
    maximum_lag: int = 240,
) -> tuple[float, int, float, int]:
    series = np.asarray(values, dtype=float)
    times = pd.DatetimeIndex(timestamps)
    valid = np.isfinite(series)
    series = series[valid]
    times = times[valid]
    if len(series) < 3 or np.nanstd(series) == 0:
        return float(len(series)), 0, np.nan, 0
    gaps = np.diff(times.asi8) / 1e9
    boundaries = np.flatnonzero(gaps > expected_stride_seconds + 0.01) + 1
    segments = np.split(series, boundaries)
    centered = series - series.mean()
    denominator = float(np.dot(centered, centered))
    centered_segments = np.split(centered, boundaries)
    autocorrelations: list[float] = []
    for lag in range(1, min(len(series) // 2, maximum_lag) + 1):
        numerator = sum(
            float(np.dot(segment[:-lag], segment[lag:]))
            for segment in centered_segments
            if len(segment) > lag
        )
        autocorrelations.append(numerator / denominator)
    lag1 = autocorrelations[0] if autocorrelations else np.nan

    # Geyer's initial-positive sequence starts with rho_0 + rho_1, followed by
    # rho_2 + rho_3, rho_4 + rho_5, and so on. Retain pairs only up to the
    # first non-positive sum.
    paired_sum = 0.0
    used_lags = 0
    pair_sums: list[tuple[float, int]] = []
    if autocorrelations:
        pair_sums.append((1.0 + autocorrelations[0], 1))
    for pair_start in range(1, len(autocorrelations) - 1, 2):
        pair_sums.append(
            (
                autocorrelations[pair_start] + autocorrelations[pair_start + 1],
                pair_start + 2,
            )
        )
    for pair_sum, last_lag in pair_sums:
        if pair_sum <= 0:
            break
        paired_sum += pair_sum
        used_lags = last_lag
    integrated_autocorrelation_time = max(1.0, -1.0 + 2.0 * paired_sum)
    ess = len(series) / integrated_autocorrelation_time
    return (
        float(max(1.0, min(len(series), ess))),
        used_lags,
        lag1,
        int(len(boundaries)),
    )


def _calibration_diagnostics(
    timeline: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hollin = config["hollin_hill"]
    segments = _pre_rain_segments(hollin)
    score = timeline.set_index("timestamp")["slope_score"]
    primary_series = score[
        (score.index >= segments["threshold_calibration_start"])
        & (score.index < segments["threshold_calibration_end"])
    ]
    primary = primary_series.to_numpy(float)
    maximum_lag = 240
    ess, used_lags, lag1, gap_count = _effective_sample_size(
        primary,
        pd.DatetimeIndex(primary_series.index),
        expected_stride_seconds=float(hollin["stride_seconds"]),
        maximum_lag=maximum_lag,
    )
    diagnostic_rows: list[dict[str, object]] = []
    for quantile in [0.95, 0.975, 0.99, 0.995, 0.999]:
        rank = quantile * (len(primary) - 1)
        threshold = float(np.quantile(primary, quantile))
        exceedance = primary >= threshold
        cluster_starts = exceedance & np.r_[True, ~exceedance[:-1]]
        cluster_ids = np.cumsum(cluster_starts)
        cluster_lengths = [
            int((cluster_ids[exceedance] == cluster_id).sum())
            for cluster_id in np.unique(cluster_ids[exceedance])
        ]
        diagnostic_rows.append(
            {
                "quantile": quantile,
                "quantile_method": "numpy_linear_Hyndman_Fan_type_7",
                "calibration_rows": int(len(primary)),
                "overlapping_window_seconds": int(hollin["window_seconds"]),
                "stride_seconds": int(hollin["stride_seconds"]),
                "order_statistic_zero_based_rank": rank,
                "lower_order_index": int(np.floor(rank)),
                "upper_order_index": int(np.ceil(rank)),
                "lower_order_rank_from_largest": int(len(primary) - np.floor(rank)),
                "upper_order_rank_from_largest": int(len(primary) - np.ceil(rank)),
                "nominal_upper_tail_rows": float(len(primary) * (1.0 - quantile)),
                "empirical_rows_at_or_above_threshold": int(exceedance.sum()),
                "exceedance_clusters": int(cluster_starts.sum()),
                "maximum_exceedance_cluster_rows": max(cluster_lengths, default=0),
                "lag1_autocorrelation": lag1,
                "initial_positive_sequence_lags": used_lags,
                "effective_sample_size_approx": ess,
                "autocorrelation_estimator": "pooled biased autocovariance over contiguous segments",
                "maximum_autocorrelation_lag": maximum_lag,
                "truncation_rule": (
                    "Geyer initial positive sequence: (rho_0 + rho_1), "
                    "(rho_2 + rho_3), ..."
                ),
                "acquisition_gaps_split_before_autocorrelation": gap_count,
                "ess_interpretation": "score-series dependence diagnostic, not extreme-quantile effective sample size",
                "supported_as_primary_operating_point": quantile <= 0.995,
            }
        )

    sensitivity_rows: list[dict[str, object]] = []
    end_times = [pd.Timestamp("2021-01-13 08:00:00"), pd.Timestamp("2021-01-13 10:00:00"), pd.Timestamp("2021-01-13 12:00:00")]
    segments_to_test: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    for hours in (2, 4, 8):
        end = pd.Timestamp("2021-01-13 10:00:00")
        segments_to_test.append((f"length_{hours}h_end_1000", end - pd.Timedelta(hours=hours), end))
    for end in end_times:
        segments_to_test.append((f"shift_4h_end_{end:%H%M}", end - pd.Timedelta(hours=4), end))
    seen: set[tuple[pd.Timestamp, pd.Timestamp]] = set()
    for name, start, end in segments_to_test:
        if (start, end) in seen:
            continue
        seen.add((start, end))
        local_series = score[(score.index >= start) & (score.index < end)]
        values = local_series.to_numpy(float)
        local_ess, _, local_lag1, local_gap_count = _effective_sample_size(
            values,
            pd.DatetimeIndex(local_series.index),
            expected_stride_seconds=float(hollin["stride_seconds"]),
            maximum_lag=maximum_lag,
        )
        for quantile in (0.99, 0.995):
            sensitivity_rows.append(
                {
                    "segment": name,
                    "start": start,
                    "end_exclusive": end,
                    "duration_hours": (end - start).total_seconds() / 3600.0,
                    "rows": int(len(values)),
                    "quantile": quantile,
                    "threshold": float(np.quantile(values, quantile)),
                    "lag1_autocorrelation": local_lag1,
                    "effective_sample_size_approx": local_ess,
                    "acquisition_gaps_split_before_autocorrelation": local_gap_count,
                    "uses_post_rain_data": False,
                }
            )
    return pd.DataFrame(diagnostic_rows), pd.DataFrame(sensitivity_rows)


def _rainfall_and_localization_diagnostics(
    timeline: pd.DataFrame, intervals: list[LabelInterval]
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    score_columns = [column for column in timeline if column.startswith("section_score_")]
    for rain_column in RAIN_COLUMNS:
        rows.append(
            {
                "diagnostic": "spearman_correlation",
                "scope": "full_record",
                "variable": rain_column,
                "section": "slope_score",
                "value": float(timeline["slope_score"].corr(timeline[rain_column], method="spearman")),
            }
        )
    for interval in intervals:
        mask = (timeline["timestamp"] >= interval.start) & (timeline["timestamp"] <= interval.end)
        for column in score_columns:
            rows.append(
                {
                    "diagnostic": "median_section_score_in_target_interval",
                    "scope": interval.name,
                    "variable": "section_score",
                    "section": column.rsplit("_", 1)[-1],
                    "value": float(timeline.loc[mask, column].median()),
                }
            )
    return pd.DataFrame(rows)


def _plot_causal_replay(
    timeline: pd.DataFrame,
    states: np.ndarray,
    intervals: list[LabelInterval],
    saa_velocity: pd.DataFrame,
    thresholds: dict[str, float],
    output: Path,
) -> None:
    colors = {"head_scarp_onset": "#7B2CBF", "rupture_zone_triggering": "#C1121F"}
    fig = plt.figure(figsize=(14, 9.4), constrained_layout=True)
    grid = fig.add_gridspec(4, 1, height_ratios=[0.15, 1.0, 2.0, 1.2])
    legend_axis = fig.add_subplot(grid[0])
    legend_axis.axis("off")
    axes = [fig.add_subplot(grid[1])]
    axes.append(fig.add_subplot(grid[2], sharex=axes[0]))
    axes.append(fig.add_subplot(grid[3], sharex=axes[0]))
    times = timeline["timestamp"]
    axes[0].bar(
        times,
        timeline["rainfall_mm_30min"],
        width=0.018,
        color="#2878B5",
        edgecolor="none",
    )
    axes[0].set_ylabel("Rainfall\n(mm/30 min)")
    axes[0].set_title("a  Rainfall", loc="left", fontweight="bold")

    axes[1].plot(times, timeline["slope_score"], color="#202020", lw=0.8, label="Slope score")
    axes[1].axhline(
        thresholds["watch"], color="#E69F00", lw=1.3, label="Lower q0.990"
    )
    axes[1].axhline(
        thresholds["high"], color="#D55E00", lw=1.3, label="Upper q0.995 (illustrative)"
    )
    score_floor = min(-2.0, float(np.nanpercentile(timeline["slope_score"], 0.5)))
    axes[1].fill_between(
        times,
        score_floor,
        np.where(states >= 1, timeline["slope_score"], score_floor),
        where=states >= 1,
        color="#E69F00",
        alpha=0.18,
        step="post",
        edgecolor="none",
        linewidth=0,
        label="Declared lower exceedance",
    )
    axes[1].fill_between(
        times,
        score_floor,
        np.where(states >= 2, timeline["slope_score"], score_floor),
        where=states >= 2,
        color="#D55E00",
        alpha=0.22,
        step="post",
        edgecolor="none",
        linewidth=0,
        label="Declared upper exceedance",
    )
    axes[1].set_yscale("symlog", linthresh=1.0)
    axes[1].set_ylabel("Top-two mean\nrobust score")
    axes[1].set_title(
        "b  DAS score and declared exceedance",
        loc="left",
        fontweight="bold",
    )
    handles, legend_labels = axes[1].get_legend_handles_labels()
    legend_axis.legend(
        handles,
        legend_labels,
        loc="center",
        ncol=5,
        frameon=False,
        fontsize=9,
    )

    primary = saa_velocity.copy()
    for lobe, group in primary.groupby("lobe", sort=True):
        ratio = group["absolute_velocity_m_per_s"] / group["threshold_3mad_m_per_s"]
        axes[2].plot(group["timestamp"], ratio, marker="o", ms=2.5, lw=0.8, label=str(lobe))
    axes[2].axhline(1.0, color="#C1121F", lw=1.0, ls="--", label="3-MAD threshold")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("ShapeArray proxy /\npre-rain threshold")
    axes[2].set_title("c  ShapeArray-derived proxy", loc="left", fontweight="bold")
    axes[2].legend(
        ncol=3,
        fontsize=9,
        loc="upper right",
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
    )

    for axis in axes:
        axis.grid(alpha=0.18, axis="y")
        for interval in intervals[:2]:
            axis.axvspan(
                interval.start,
                interval.end,
                facecolor=colors.get(interval.name, "#777777"),
                alpha=0.10,
                edgecolor="none",
            )
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d Jan\n%H:%M"))
    axes[-1].set_xlabel("Time (UTC)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=500)
    plt.close(fig)


def _plot_pareto(surface: pd.DataFrame, continuous: pd.DataFrame, output: Path) -> None:
    fig = plt.figure(figsize=(13, 8.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85])
    burden_axis = fig.add_subplot(grid[0, 0])
    latency_axis = fig.add_subplot(grid[0, 1])
    scenario_axis = fig.add_subplot(grid[1, :])

    quantiles = sorted(surface["threshold_quantile"].unique())
    persistence = sorted(surface["persistence_steps"].unique())

    def draw_heatmap(axis: plt.Axes, column: str, title: str, label: str, cmap: str) -> None:
        matrix = (
            surface.pivot(index="threshold_quantile", columns="persistence_steps", values=column)
            .loc[quantiles, persistence]
            .to_numpy(float)
        )
        image = axis.imshow(matrix, aspect="auto", cmap=cmap)
        for row in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row, column_index]
                rgba = image.cmap(image.norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                axis.text(
                    column_index,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#202020" if luminance > 0.55 else "white",
                )
        axis.set_xticks(range(len(persistence)), [str(int(value)) for value in persistence])
        axis.set_yticks(range(len(quantiles)), [f"{value:.3f}" for value in quantiles])
        axis.set_xlabel("Persistence steps")
        axis.set_ylabel("Threshold quantile")
        axis.set_title(title, loc="left", fontweight="bold")
        colorbar = fig.colorbar(image, ax=axis, shrink=0.82)
        colorbar.set_label(label)

    draw_heatmap(
        burden_axis,
        "post_rain_alert_burden_hours",
        "a  Post-rain exceedance burden",
        "Burden (h)",
        "viridis",
    )
    draw_heatmap(
        latency_axis,
        "head_scarp_point_anchor_latency_h",
        "b  Head-scarp point-anchor declaration delay",
        "Delay (h)",
        "magma_r",
    )
    timing = continuous[
        (continuous["target"] == "rupture_zone_triggering")
        & (continuous["level"] == "lower_exceedance")
    ].copy()
    scenario_axis.plot(
        timing["possible_onset_time"],
        timing["next_new_episode_latency_hours"],
        color="#C1121F",
        lw=1.5,
        label="Delay to next declaration",
    )
    active = timing["alert_active_at_onset"].to_numpy(bool)
    scenario_axis.fill_between(
        timing["possible_onset_time"],
        0,
        timing["next_new_episode_latency_hours"].max(),
        where=active,
        color="#E69F00",
        alpha=0.18,
        label="Declared exceedance active at anchor",
    )
    scenario_axis.axvline(
        pd.Timestamp("2021-01-14 03:00:00"),
        color="#202020",
        ls="--",
        lw=1.0,
        label="Rupture anchor: 03:00 UTC",
    )
    scenario_axis.set_title(
        "c  Continuous rupture-anchor scenarios (lower threshold, five-step persistence)",
        loc="left",
        fontweight="bold",
    )
    scenario_axis.set_xlabel("Possible rupture anchor on 14 January 2021 (UTC)")
    scenario_axis.set_ylabel("Delay to next declaration (h)")
    scenario_axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    scenario_axis.legend(fontsize=9, ncol=3, loc="upper right")
    scenario_axis.grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=500)
    plt.close(fig)


@app.command()
def main(
    config_path: Path = typer.Option(
        Path("configs/engineering_geology_revision.yaml"), "--config"
    ),
) -> None:
    config = _read_config(config_path)
    hollin = config["hollin_hill"]
    output_root = _project_path(config["revision"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)

    features = _load_features(config)
    timeline, normalization = _build_slope_score(features, config)
    intervals, provenance = _label_intervals(config)
    saa_velocity, saa_onsets, saa_intervals, saa_sensor_velocity = _shape_array_onsets(config)

    segments = _pre_rain_segments(hollin)
    normalization_mask = (
        (timeline["timestamp"] >= segments["normalization_fit_start"])
        & (timeline["timestamp"] < segments["normalization_fit_end"])
    )
    threshold_mask = (
        (timeline["timestamp"] >= segments["threshold_calibration_start"])
        & (timeline["timestamp"] < segments["threshold_calibration_end"])
    )
    background_mask = (
        (timeline["timestamp"] >= segments["background_holdout_start"])
        & (timeline["timestamp"] < segments["background_holdout_end"])
    )
    if timeline.loc[threshold_mask, "timestamp"].max() >= pd.Timestamp(hollin["rainfall_start"]):
        raise ValueError("Threshold calibration includes data at or after rainfall onset.")
    score = timeline["slope_score"].to_numpy(float)
    fixed = hollin["fixed_operating_point"]
    thresholds = {
        "watch": float(np.quantile(score[threshold_mask.to_numpy()], float(fixed["watch_quantile"]))),
        "high": float(np.quantile(score[threshold_mask.to_numpy()], float(fixed["high_alert_quantile"]))),
    }
    states = persistent_states_time_aware(
        timeline["timestamp"],
        score,
        watch_threshold=thresholds["watch"],
        high_threshold=thresholds["high"],
        persistence_steps=int(fixed["persistence_steps"]),
        max_gap_seconds=float(hollin["stride_seconds"]) + 0.01,
    )
    timeline["fixed_alert_state"] = states
    timeline["fixed_watch_or_higher"] = states >= 1
    timeline["fixed_high_alert"] = states >= 2
    episodes = _episode_records(
        timeline,
        states,
        stride_seconds=float(hollin["stride_seconds"]),
        operating_point="pre_rain_q99_q995_persistence5",
        persistence_steps=int(fixed["persistence_steps"]),
    )
    outcomes = _fixed_outcomes(
        timeline,
        states,
        episodes,
        intervals,
        provenance,
        saa_intervals,
        thresholds,
        config,
    )
    pareto = _pareto_surface(timeline, threshold_mask, intervals, provenance, config)
    availability_timestamps, availability_support = _availability_summaries(
        timeline,
        intervals,
        provenance,
        saa_intervals,
        config,
    )
    availability_sensitivity = _top_two_availability_sensitivity(
        timeline,
        threshold_mask,
        intervals,
        provenance,
        config,
    )
    continuous_timing, episode_relations = _continuous_interval_sensitivity(
        timeline, episodes, intervals, config
    )
    interval_state_summary = _interval_state_summary(continuous_timing)
    calibration_diagnostics, calibration_sensitivity = _calibration_diagnostics(
        timeline, config
    )
    rainfall_localization = _rainfall_and_localization_diagnostics(timeline, intervals)

    threshold_records = pd.DataFrame(
        [
            {
                "level": "watch_or_higher",
                "quantile": float(fixed["watch_quantile"]),
                "threshold_value": thresholds["watch"],
            },
            {
                "level": "high_alert",
                "quantile": float(fixed["high_alert_quantile"]),
                "threshold_value": thresholds["high"],
            },
        ]
    )
    threshold_records["persistence_steps"] = int(fixed["persistence_steps"])
    threshold_records["calibration_start"] = segments["threshold_calibration_start"]
    threshold_records["calibration_end_exclusive"] = segments["threshold_calibration_end"]
    threshold_records["calibration_role"] = "threshold_calibration"
    threshold_records["normalization_fit_start"] = segments["normalization_fit_start"]
    threshold_records["normalization_fit_end_exclusive"] = segments["normalization_fit_end"]
    threshold_records["background_holdout_start"] = segments["background_holdout_start"]
    threshold_records["background_holdout_end_exclusive"] = segments["background_holdout_end"]
    threshold_records["maximum_calibration_input_time"] = timeline.loc[
        threshold_mask, "latest_input_timestamp"
    ].max()
    threshold_records["calibration_rows"] = int(threshold_mask.sum())
    threshold_records["uses_post_rain_data"] = False
    threshold_records["selected_using_rupture_timing"] = False
    threshold_records = threshold_records.merge(
        calibration_diagnostics.rename(columns={"quantile": "diagnostic_quantile"}),
        left_on="quantile",
        right_on="diagnostic_quantile",
        how="left",
    ).drop(columns=["diagnostic_quantile"])
    if "calibration_rows_x" in threshold_records:
        threshold_records = threshold_records.rename(columns={"calibration_rows_x": "calibration_rows"})
        threshold_records = threshold_records.drop(columns=["calibration_rows_y"])

    primary_multiplier = int(hollin["shapearray"]["primary_mad_multiplier"])
    if primary_multiplier in saa_intervals:
        independent = saa_intervals[primary_multiplier]
        provenance = pd.concat(
            [
                provenance,
                pd.DataFrame(
                    [
                        {
                            "target_id": independent.name,
                            "interval_start": independent.start,
                            "point_anchor": independent.start + (independent.end - independent.start) / 2,
                            "interval_end": independent.end,
                            "uncertainty_minutes_each_side": np.nan,
                            "label_provenance_class": "shapearray_velocity_rule_interval",
                            "provenance": independent.provenance,
                            "independence": independent.independence,
                            "source_repository": "Hollin Hill public ShapeArray files",
                            "source_commit": "not_applicable",
                            "source_path": str(_project_path(hollin["raw_dir"])),
                            "exact_bounds_recovered": True,
                            "scenario_sensitivity_not_confidence_interval": True,
                            "audit_note": "Two consecutive post-rain absolute-velocity samples above the pre-rain median plus 3 unscaled MAD.",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    paths = {
        "timeline": output_root / "hollin_causal_replay_timeline.csv",
        "episodes": output_root / "hollin_alert_episodes.csv",
        "normalization": output_root / "hollin_pre_rain_normalization.csv",
        "thresholds": output_root / "hollin_fixed_thresholds.csv",
        "calibration_diagnostics": output_root / "hollin_calibration_order_statistics.csv",
        "calibration_sensitivity": output_root / "hollin_calibration_segment_sensitivity.csv",
        "continuous_timing": output_root / "hollin_continuous_onset_sensitivity.csv",
        "interval_state_summary": output_root / "hollin_interval_state_summary.csv",
        "episode_relations": output_root / "hollin_episode_interval_relations.csv",
        "rainfall_localization": output_root / "hollin_rainfall_localization_diagnostics.csv",
        "availability": output_root / "hollin_section_availability.csv",
        "monitoring_support": output_root / "hollin_target_monitoring_support.csv",
        "availability_sensitivity": output_root / "hollin_top_two_availability_sensitivity.csv",
        "label_provenance": output_root / "hollin_label_provenance.csv",
        "saa_velocity": output_root / "hollin_shapearray_velocity.csv",
        "saa_sensor_velocity": output_root / "hollin_shapearray_sensor_velocity.csv",
        "saa_onsets": output_root / "hollin_shapearray_onset_sensitivity.csv",
        "outcomes": output_root / "table_3_hollin_causal_replay.csv",
        "pareto": output_root / "hollin_alert_pareto_surface.csv",
        "figure_causal": output_root / "figure_3_hollin_causal_replay.png",
        "figure_pareto": output_root / "figure_4_hollin_alert_pareto.png",
        "summary": output_root / "hollin_causal_replay_summary.json",
    }
    timeline.to_csv(paths["timeline"], index=False)
    episodes.to_csv(paths["episodes"], index=False)
    normalization.to_csv(paths["normalization"], index=False)
    threshold_records.to_csv(paths["thresholds"], index=False)
    calibration_diagnostics.to_csv(paths["calibration_diagnostics"], index=False)
    calibration_sensitivity.to_csv(paths["calibration_sensitivity"], index=False)
    continuous_timing.to_csv(paths["continuous_timing"], index=False)
    interval_state_summary.to_csv(paths["interval_state_summary"], index=False)
    episode_relations.to_csv(paths["episode_relations"], index=False)
    rainfall_localization.to_csv(paths["rainfall_localization"], index=False)
    availability_timestamps.to_csv(paths["availability"], index=False)
    availability_support.to_csv(paths["monitoring_support"], index=False)
    availability_sensitivity.to_csv(paths["availability_sensitivity"], index=False)
    provenance.to_csv(paths["label_provenance"], index=False)
    saa_velocity.to_csv(paths["saa_velocity"], index=False)
    saa_sensor_velocity.to_csv(paths["saa_sensor_velocity"], index=False)
    saa_onsets.to_csv(paths["saa_onsets"], index=False)
    outcomes.to_csv(paths["outcomes"], index=False)
    pareto.to_csv(paths["pareto"], index=False)
    _plot_causal_replay(
        timeline,
        states,
        intervals,
        saa_velocity,
        thresholds,
        paths["figure_causal"],
    )
    _plot_pareto(pareto, continuous_timing, paths["figure_pareto"])

    stride_hours = float(hollin["stride_seconds"]) / 3600.0
    rain_start = pd.Timestamp(hollin["rainfall_start"])
    post_rain_mask = (timeline["timestamp"] >= rain_start).to_numpy()
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "unique_score_timestamps": int(len(timeline)),
        "monitored_hours": float(len(timeline) * stride_hours),
        "post_rain_monitored_hours": float(post_rain_mask.sum() * stride_hours),
        "normalization_rows": int(normalization_mask.sum()),
        "threshold_calibration_rows": int(threshold_mask.sum()),
        "threshold_calibration_effective_sample_size_approx": float(
            calibration_diagnostics["effective_sample_size_approx"].iloc[0]
        ),
        "quantile_method": "numpy_linear_Hyndman_Fan_type_7",
        "q0995_order_statistic_statement": "interpolates between the fourth- and third-largest calibration scores",
        "score_series_ess_is_not_extreme_quantile_ess": True,
        "ess_autocorrelation_estimator": "pooled biased autocovariance over contiguous segments",
        "ess_maximum_lag": 240,
        "ess_truncation_rule": (
            "Geyer initial positive sequence: (rho_0 + rho_1), "
            "(rho_2 + rho_3), ..."
        ),
        "ess_gap_treatment": "split at acquisition gaps; omit all cross-gap lag pairs",
        "background_holdout_rows": int(background_mask.sum()),
        "threshold_calibration_watch_alert_hours": float(
            ((states >= 1) & threshold_mask.to_numpy()).sum() * stride_hours
        ),
        "threshold_calibration_high_alert_hours": float(
            ((states >= 2) & threshold_mask.to_numpy()).sum() * stride_hours
        ),
        "background_holdout_watch_alert_hours": float(
            ((states >= 1) & background_mask.to_numpy()).sum() * stride_hours
        ),
        "background_holdout_high_alert_hours": float(
            ((states >= 2) & background_mask.to_numpy()).sum() * stride_hours
        ),
        "maximum_calibration_input_time": str(
            timeline.loc[threshold_mask, "latest_input_timestamp"].max()
        ),
        "pre_rain_segments": {key: str(value) for key, value in segments.items()},
        "rainfall_start": hollin["rainfall_start"],
        "window_seconds": int(hollin["window_seconds"]),
        "stride_seconds": int(hollin["stride_seconds"]),
        "watch_threshold": thresholds["watch"],
        "high_alert_threshold": thresholds["high"],
        "persistence_steps": int(fixed["persistence_steps"]),
        "fixed_persistence_declaration_delay_seconds": (
            int(fixed["persistence_steps"]) - 1
        )
        * float(hollin["stride_seconds"]),
        "operational_state_and_detection_latency_use_declaration_time": True,
        "all_scores_are_trailing": True,
        "all_calibration_is_pre_rain": True,
        "normalization_threshold_and_background_are_sequential": True,
        "thresholds_selected_without_rupture_timing": True,
        "fixed_q099_q0995_pair_is_illustrative": True,
        "primary_threshold_result_is_complete_sensitivity_surface": True,
        "pre_rain_fixed_means_parameters_frozen_during_replay_not_preregistered_design": True,
        "pre_onset_alerts_counted_as_detections": False,
        "onset_detection_requires_new_episode_start": True,
        "label_intervals_are_scenarios_not_confidence_intervals": True,
        "shape_array_primary_onset": (
            {
                "start": str(saa_intervals[primary_multiplier].start),
                "end": str(saa_intervals[primary_multiplier].end),
                "provenance": saa_intervals[primary_multiplier].provenance,
            }
            if primary_multiplier in saa_intervals
            else None
        ),
        "claim_boundary": (
            "The pre-rain-fixed retrospective replay describes alert timing and burden within one observed Hollin Hill event. "
            "It does not estimate event-level generalization or an operational false-alarm rate."
        ),
        "outputs": {name: str(path) for name, path in paths.items() if name != "summary"},
    }
    paths["summary"].write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    app()
