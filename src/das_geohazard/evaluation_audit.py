from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss


@dataclass(frozen=True)
class LabelInterval:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    provenance: str
    independence: str

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"Label interval {self.name!r} ends before it starts.")


@dataclass(frozen=True)
class PurgedBlock:
    block_id: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_index: np.ndarray
    test_index: np.ndarray


def robust_center_scale(values: Sequence[float] | np.ndarray | pd.Series) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return 0.0, 1.0
    center = float(np.median(finite))
    scale = float(np.median(np.abs(finite - center)) * 1.4826)
    return center, max(scale, 1e-12)


def collapse_to_unique_timestamps(
    frame: pd.DataFrame,
    *,
    timestamp_column: str,
    invariant_columns: Sequence[str],
) -> pd.DataFrame:
    """Return one row per timestamp after proving global columns are invariant."""

    required = [timestamp_column, *invariant_columns]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing timestamp-collapse columns: {missing}")
    ordered = frame.copy()
    ordered[timestamp_column] = pd.to_datetime(ordered[timestamp_column])
    for column in invariant_columns:
        counts = ordered.groupby(timestamp_column, sort=False)[column].nunique(dropna=False)
        bad = counts[counts > 1]
        if not bad.empty:
            raise ValueError(
                f"Column {column!r} is not invariant within {len(bad)} timestamp groups."
            )
    return (
        ordered.sort_values(timestamp_column)
        .drop_duplicates(timestamp_column, keep="first")
        .reset_index(drop=True)
    )


def timestamp_overlap(left: Iterable[pd.Timestamp], right: Iterable[pd.Timestamp]) -> pd.DatetimeIndex:
    left_index = pd.DatetimeIndex(pd.to_datetime(list(left))).unique()
    right_index = pd.DatetimeIndex(pd.to_datetime(list(right))).unique()
    return left_index.intersection(right_index).sort_values()


def iter_purged_time_blocks(
    frame: pd.DataFrame,
    *,
    timestamp_column: str,
    block_hours: float,
    purge_minutes: float,
) -> Iterator[PurgedBlock]:
    if block_hours <= 0:
        raise ValueError("block_hours must be positive.")
    if purge_minutes < 0:
        raise ValueError("purge_minutes cannot be negative.")
    times = pd.to_datetime(frame[timestamp_column]).reset_index(drop=True)
    if times.empty:
        return
    start = times.min().floor("h")
    stop = times.max() + pd.Timedelta(nanoseconds=1)
    block = pd.Timedelta(hours=block_hours)
    purge = pd.Timedelta(minutes=purge_minutes)
    block_id = 0
    while start < stop:
        end = start + block
        test_mask = (times >= start) & (times < end)
        if test_mask.any():
            train_mask = (times < start - purge) | (times >= end + purge)
            yield PurgedBlock(
                block_id=block_id,
                test_start=start,
                test_end=end,
                train_index=np.flatnonzero(train_mask.to_numpy()),
                test_index=np.flatnonzero(test_mask.to_numpy()),
            )
            block_id += 1
        start = end


def binary_descriptive_metrics(y_true: Sequence[int], probability: Sequence[float]) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=int)
    score = np.asarray(probability, dtype=float)
    if truth.shape != score.shape:
        raise ValueError("Truth and probability arrays must have the same shape.")
    if np.unique(truth).size < 2:
        return {"average_precision": np.nan, "balanced_accuracy": np.nan, "brier": np.nan}
    prediction = (score >= 0.5).astype(int)
    return {
        "average_precision": float(average_precision_score(truth, score)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "brier": float(brier_score_loss(truth, score)),
    }


def persistent_states(
    score: Sequence[float],
    *,
    watch_threshold: float,
    high_threshold: float,
    persistence_steps: int,
) -> np.ndarray:
    if high_threshold < watch_threshold:
        raise ValueError("high_threshold must be at least watch_threshold.")
    if persistence_steps < 1:
        raise ValueError("persistence_steps must be at least one.")
    raw = np.zeros(len(score), dtype=np.int8)
    values = np.asarray(score, dtype=float)
    raw[values >= watch_threshold] = 1
    raw[values >= high_threshold] = 2
    persisted = np.zeros_like(raw)
    for idx in range(persistence_steps - 1, len(raw)):
        window = raw[idx - persistence_steps + 1 : idx + 1]
        if np.all(window >= 2):
            persisted[idx] = 2
        elif np.all(window >= 1):
            persisted[idx] = 1
    return persisted


def persistent_states_time_aware(
    timestamps: Sequence[pd.Timestamp],
    score: Sequence[float],
    *,
    watch_threshold: float,
    high_threshold: float,
    persistence_steps: int,
    max_gap_seconds: float,
) -> np.ndarray:
    """Apply persistence independently within contiguous monitored segments."""

    times = pd.DatetimeIndex(pd.to_datetime(list(timestamps)))
    values = np.asarray(score, dtype=float)
    if len(times) != len(values):
        raise ValueError("timestamps and score must have equal length.")
    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive.")
    if len(times) == 0:
        return np.zeros(0, dtype=np.int8)
    gaps = np.diff(times.asi8) / 1e9
    if np.any(gaps <= 0):
        raise ValueError("timestamps must be strictly increasing.")
    boundaries = np.flatnonzero(gaps > max_gap_seconds) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(times)]
    states = np.zeros(len(times), dtype=np.int8)
    for start, stop in zip(starts, stops, strict=True):
        states[start:stop] = persistent_states(
            values[start:stop],
            watch_threshold=watch_threshold,
            high_threshold=high_threshold,
            persistence_steps=persistence_steps,
        )
    return states


def alert_episodes(
    timestamps: Sequence[pd.Timestamp],
    states: Sequence[int],
    *,
    sample_step_seconds: float,
) -> pd.DataFrame:
    times = pd.DatetimeIndex(pd.to_datetime(list(timestamps)))
    state_array = np.asarray(states, dtype=np.int8)
    if len(times) != len(state_array):
        raise ValueError("timestamps and states must have equal length.")
    columns = ["episode_id", "severity", "start", "end", "duration_hours", "n_steps"]
    if len(times) == 0:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    active_start: int | None = None
    active_state = 0
    episode_id = 0
    for idx in range(len(state_array) + 1):
        value = int(state_array[idx]) if idx < len(state_array) else 0
        if active_start is None and value > 0:
            active_start = idx
            active_state = value
            continue
        if active_start is None:
            continue
        if value == active_state:
            continue
        end_index = idx - 1
        n_steps = end_index - active_start + 1
        rows.append(
            {
                "episode_id": episode_id,
                "severity": "high_alert" if active_state == 2 else "watch",
                "start": times[active_start],
                "end": times[end_index],
                "duration_hours": n_steps * sample_step_seconds / 3600.0,
                "n_steps": n_steps,
            }
        )
        episode_id += 1
        active_start = idx if value > 0 else None
        active_state = value
    return pd.DataFrame(rows, columns=columns)


def alert_episodes_time_aware(
    timestamps: Sequence[pd.Timestamp],
    states: Sequence[int],
    *,
    sample_step_seconds: float,
    max_gap_seconds: float,
) -> pd.DataFrame:
    """Extract episodes without joining alert states across unmonitored gaps."""

    times = pd.DatetimeIndex(pd.to_datetime(list(timestamps)))
    state_array = np.asarray(states, dtype=np.int8)
    if len(times) != len(state_array):
        raise ValueError("timestamps and states must have equal length.")
    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive.")
    if len(times) == 0:
        return alert_episodes(times, state_array, sample_step_seconds=sample_step_seconds)
    gaps = np.diff(times.asi8) / 1e9
    if np.any(gaps <= 0):
        raise ValueError("timestamps must be strictly increasing.")
    boundaries = np.flatnonzero(gaps > max_gap_seconds) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(times)]
    frames: list[pd.DataFrame] = []
    next_episode_id = 0
    for start, stop in zip(starts, stops, strict=True):
        segment = alert_episodes(
            times[start:stop],
            state_array[start:stop],
            sample_step_seconds=sample_step_seconds,
        )
        if segment.empty:
            continue
        segment["episode_id"] = np.arange(next_episode_id, next_episode_id + len(segment))
        next_episode_id += len(segment)
        frames.append(segment)
    if not frames:
        return alert_episodes([], [], sample_step_seconds=sample_step_seconds)
    return pd.concat(frames, ignore_index=True)


def first_episode_start_at_or_after(
    episodes: pd.DataFrame,
    onset: pd.Timestamp,
) -> pd.Timestamp | pd.NaT:
    """Return the first new episode start on or after an onset.

    An episode that began before ``onset`` is deliberately excluded even when it
    remains active across the onset. This keeps pre-onset alert burden separate
    from onset-detection success.
    """

    if "start" not in episodes.columns:
        raise ValueError("episodes must contain a start column.")
    starts = pd.to_datetime(episodes["start"], errors="coerce")
    candidates = starts[starts >= pd.Timestamp(onset)]
    if candidates.empty:
        return pd.NaT
    return pd.Timestamp(candidates.min())


def merge_detection_times(
    detection_times: Sequence[pd.Timestamp],
    *,
    merge_gap_seconds: float,
) -> pd.DataFrame:
    if merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds cannot be negative.")
    times = pd.DatetimeIndex(pd.to_datetime(list(detection_times))).sort_values().unique()
    columns = ["detection_id", "start", "end", "n_windows"]
    if len(times) == 0:
        return pd.DataFrame(columns=columns)
    gap = pd.Timedelta(seconds=merge_gap_seconds)
    rows: list[dict[str, object]] = []
    start = times[0]
    end = times[0]
    count = 1
    for current in times[1:]:
        if current - end < gap:
            end = current
            count += 1
            continue
        rows.append({"detection_id": len(rows), "start": start, "end": end, "n_windows": count})
        start = end = current
        count = 1
    rows.append({"detection_id": len(rows), "start": start, "end": end, "n_windows": count})
    return pd.DataFrame(rows, columns=columns)


def match_event_intervals(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    *,
    tolerance_seconds: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match event and detection intervals without depending on input row order."""

    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds cannot be negative.")
    required = {"start", "end"}
    if not required.issubset(events.columns) or not required.issubset(detections.columns):
        raise ValueError("Events and detections require start and end columns.")
    event_rows = events.copy().reset_index(drop=True)
    detection_rows = detections.copy().reset_index(drop=True)
    event_rows["start"] = pd.to_datetime(event_rows["start"])
    event_rows["end"] = pd.to_datetime(event_rows["end"])
    detection_rows["start"] = pd.to_datetime(detection_rows["start"])
    detection_rows["end"] = pd.to_datetime(detection_rows["end"])
    event_rows = event_rows.sort_values(["start", "end"]).reset_index(drop=True)
    detection_rows = detection_rows.sort_values(["start", "end"]).reset_index(drop=True)
    tolerance = pd.Timedelta(seconds=tolerance_seconds)
    event_matches: list[list[int]] = [[] for _ in range(len(event_rows))]
    detection_matches: list[list[int]] = [[] for _ in range(len(detection_rows))]
    for event_idx, event in event_rows.iterrows():
        mask = (detection_rows["end"] >= event["start"] - tolerance) & (
            detection_rows["start"] <= event["end"] + tolerance
        )
        for detection_idx in np.flatnonzero(mask.to_numpy()):
            event_matches[event_idx].append(int(detection_idx))
            detection_matches[detection_idx].append(int(event_idx))
    event_rows["matched"] = [bool(indices) for indices in event_matches]
    event_rows["matched_detection_ids"] = ["|".join(map(str, indices)) for indices in event_matches]
    detection_rows["matched"] = [bool(indices) for indices in detection_matches]
    detection_rows["matched_event_ids"] = ["|".join(map(str, indices)) for indices in detection_matches]
    return event_rows, detection_rows


def match_event_intervals_one_to_one(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    *,
    tolerance_seconds: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match intervals by cardinality, boundary distance, then support offset.

    Inputs are sorted chronologically before assignment. Eligibility requires
    interval overlap after expanding the event by ``tolerance_seconds``. The
    encoded assignment cost makes match cardinality primary, aggregate boundary
    distance secondary, and aggregate absolute support-start offset tertiary.
    Exact remaining ties follow chronological event and detection indices.
    """

    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds cannot be negative.")
    required = {"start", "end"}
    if not required.issubset(events.columns) or not required.issubset(detections.columns):
        raise ValueError("Events and detections require start and end columns.")
    event_rows = events.copy()
    detection_rows = detections.copy()
    event_rows["start"] = pd.to_datetime(event_rows["start"])
    event_rows["end"] = pd.to_datetime(event_rows["end"])
    detection_rows["start"] = pd.to_datetime(detection_rows["start"])
    detection_rows["end"] = pd.to_datetime(detection_rows["end"])
    if "decision_time" in detection_rows.columns:
        detection_rows["decision_time"] = pd.to_datetime(detection_rows["decision_time"])
    event_rows = event_rows.sort_values(["start", "end"]).reset_index(drop=True)
    detection_rows = detection_rows.sort_values(["start", "end"]).reset_index(drop=True)
    tolerance = pd.Timedelta(seconds=tolerance_seconds)
    n_events = len(event_rows)
    n_detections = len(detection_rows)
    eligible = np.zeros((n_events, n_detections), dtype=bool)
    pair_cost = np.zeros((n_events, n_detections), dtype=float)
    eligible_counts_event = np.zeros(n_events, dtype=int)
    eligible_counts_detection = np.zeros(n_detections, dtype=int)
    for event_index, event in event_rows.iterrows():
        eligible_rows = detection_rows[
            (detection_rows["end"] >= event["start"] - tolerance)
            & (detection_rows["start"] <= event["end"] + tolerance)
        ]
        for detection_index, detection in eligible_rows.iterrows():
            if detection["end"] < event["start"]:
                boundary_distance = (event["start"] - detection["end"]).total_seconds()
            elif detection["start"] > event["end"]:
                boundary_distance = (detection["start"] - event["end"]).total_seconds()
            else:
                boundary_distance = 0.0
            support_offset = (detection["start"] - event["start"]).total_seconds()
            eligible[event_index, detection_index] = True
            eligible_counts_event[event_index] += 1
            eligible_counts_detection[detection_index] += 1
            # The one-million factor preserves the historical assignment for the
            # released record; chronological index jitter resolves exact ties.
            pair_cost[event_index, detection_index] = (
                float(boundary_distance) * 1_000_000.0
                + abs(float(support_offset))
                + (event_index * (n_detections + 1) + detection_index) * 1e-9
            )

    pairs: list[tuple[int, int]] = []
    if n_events and n_detections and eligible.any():
        max_pair_cost = float(pair_cost[eligible].max(initial=0.0))
        unmatched_penalty = (max_pair_cost + 1.0) * (min(n_events, n_detections) + 1.0)
        ineligible_penalty = unmatched_penalty * 2.0
        # Each event has a private dummy column. A sufficiently large unmatched
        # penalty makes cardinality lexicographically primary to total latency.
        cost = np.full((n_events, n_detections + n_events), ineligible_penalty, dtype=float)
        cost[:, :n_detections][eligible] = pair_cost[eligible]
        for event_index in range(n_events):
            cost[event_index, n_detections + event_index] = unmatched_penalty
        row_ind, col_ind = linear_sum_assignment(cost)
        pairs = [
            (int(event_index), int(detection_index))
            for event_index, detection_index in zip(row_ind, col_ind, strict=True)
            if detection_index < n_detections and eligible[event_index, detection_index]
        ]
    event_rows["matched"] = False
    event_rows["matched_detection_id"] = pd.Series(pd.NA, index=event_rows.index, dtype="Int64")
    event_rows["boundary_distance_seconds"] = np.nan
    event_rows["support_start_offset_seconds"] = np.nan
    event_rows["first_window_completion_offset_seconds"] = np.nan
    # Compatibility alias for archived consumers. New reporting must use one of
    # the two explicitly named timing fields above.
    event_rows["latency_seconds"] = np.nan
    detection_rows["matched"] = False
    detection_rows["matched_event_id"] = pd.Series(
        pd.NA, index=detection_rows.index, dtype="Int64"
    )
    event_rows["eligible_detection_count"] = eligible_counts_event
    detection_rows["eligible_event_count"] = eligible_counts_detection
    for event_index, detection_index in pairs:
        event_rows.loc[event_index, "matched"] = True
        event_rows.loc[event_index, "matched_detection_id"] = detection_index
        detection_start = detection_rows.loc[detection_index, "start"]
        event_start = event_rows.loc[event_index, "start"]
        event_end = event_rows.loc[event_index, "end"]
        detection_end = detection_rows.loc[detection_index, "end"]
        if detection_end < event_start:
            boundary_distance = (event_start - detection_end).total_seconds()
        elif detection_start > event_end:
            boundary_distance = (detection_start - event_end).total_seconds()
        else:
            boundary_distance = 0.0
        support_offset = (
            detection_rows.loc[detection_index, "start"] - event_rows.loc[event_index, "start"]
        ).total_seconds()
        decision_time = (
            detection_rows.loc[detection_index, "decision_time"]
            if "decision_time" in detection_rows.columns
            else detection_start
        )
        completion_offset = (decision_time - event_start).total_seconds()
        event_rows.loc[event_index, "boundary_distance_seconds"] = boundary_distance
        event_rows.loc[event_index, "support_start_offset_seconds"] = support_offset
        event_rows.loc[event_index, "first_window_completion_offset_seconds"] = completion_offset
        event_rows.loc[event_index, "latency_seconds"] = support_offset
        detection_rows.loc[detection_index, "matched"] = True
        detection_rows.loc[detection_index, "matched_event_id"] = event_index
    return event_rows, detection_rows


def interval_lead_hours(alert_time: pd.Timestamp, interval: LabelInterval) -> tuple[float, float]:
    alert = pd.Timestamp(alert_time)
    leads = sorted(
        [
            (interval.start - alert).total_seconds() / 3600.0,
            (interval.end - alert).total_seconds() / 3600.0,
        ]
    )
    return float(leads[0]), float(leads[1])


def duration_hours(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 3600.0


def add_hours(timestamp: pd.Timestamp, hours: float) -> pd.Timestamp:
    return pd.Timestamp(timestamp) + timedelta(hours=hours)
