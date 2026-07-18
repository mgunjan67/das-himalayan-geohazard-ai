from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from das_geohazard.evaluation_audit import (
    LabelInterval,
    alert_episodes,
    alert_episodes_time_aware,
    collapse_to_unique_timestamps,
    first_episode_start_at_or_after,
    iter_purged_time_blocks,
    match_event_intervals,
    match_event_intervals_one_to_one,
    merge_detection_times,
    persistent_states,
    persistent_states_time_aware,
    timestamp_overlap,
)


def test_unique_timestamp_collapse_requires_global_invariance() -> None:
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(["2021-01-01", "2021-01-01", "2021-01-02", "2021-01-02"]),
            "section": [1, 2, 1, 2],
            "rain": [0.0, 0.0, 1.0, 1.0],
            "target": [0, 0, 1, 1],
        }
    )
    collapsed = collapse_to_unique_timestamps(
        frame, timestamp_column="time", invariant_columns=["rain", "target"]
    )
    assert len(collapsed) == 2
    broken = frame.copy()
    broken.loc[1, "target"] = 1
    with pytest.raises(ValueError, match="not invariant"):
        collapse_to_unique_timestamps(
            broken, timestamp_column="time", invariant_columns=["rain", "target"]
        )


def test_purged_blocks_exclude_neighbouring_times() -> None:
    times = pd.date_range("2021-01-01", periods=25, freq="30min")
    frame = pd.DataFrame({"time": times})
    blocks = list(
        iter_purged_time_blocks(
            frame, timestamp_column="time", block_hours=6, purge_minutes=30
        )
    )
    assert blocks
    for block in blocks:
        train_times = frame.iloc[block.train_index]["time"]
        test_times = frame.iloc[block.test_index]["time"]
        assert timestamp_overlap(train_times, test_times).empty
        assert not (
            (train_times >= test_times.min() - pd.Timedelta(minutes=30))
            & (train_times < test_times.max() + pd.Timedelta(minutes=60))
        ).any()


def test_persistence_and_episode_boundaries_are_causal() -> None:
    score = [0.0, 1.1, 1.2, 2.1, 2.2, 2.3, 0.0]
    states = persistent_states(
        score, watch_threshold=1.0, high_threshold=2.0, persistence_steps=2
    )
    assert states.tolist() == [0, 0, 1, 1, 2, 2, 0]
    times = pd.date_range("2021-01-01", periods=len(score), freq="30s")
    episodes = alert_episodes(times, states, sample_step_seconds=30)
    assert episodes["severity"].tolist() == ["watch", "high_alert"]
    assert episodes["n_steps"].tolist() == [2, 2]


def test_persistence_and_episodes_reset_across_unmonitored_gap() -> None:
    times = pd.to_datetime(
        ["2021-01-01 00:00:00", "2021-01-01 00:00:30", "2021-01-01 00:05:00"]
    )
    states = persistent_states_time_aware(
        times,
        [2.0, 2.0, 2.0],
        watch_threshold=1.0,
        high_threshold=1.5,
        persistence_steps=2,
        max_gap_seconds=30.01,
    )
    assert states.tolist() == [0, 2, 0]
    episodes = alert_episodes_time_aware(
        times,
        [1, 1, 1],
        sample_step_seconds=30,
        max_gap_seconds=30.01,
    )
    assert len(episodes) == 2
    assert episodes["n_steps"].tolist() == [2, 1]


def test_onset_detection_requires_a_new_post_onset_episode() -> None:
    episodes = pd.DataFrame(
        {
            "start": pd.to_datetime(
                ["2021-01-01 00:00:00", "2021-01-01 03:00:00"]
            ),
            "end": pd.to_datetime(
                ["2021-01-01 02:00:00", "2021-01-01 04:00:00"]
            ),
        }
    )
    onset = pd.Timestamp("2021-01-01 01:00:00")
    assert first_episode_start_at_or_after(episodes, onset) == pd.Timestamp(
        "2021-01-01 03:00:00"
    )
    assert pd.isna(
        first_episode_start_at_or_after(
            episodes, pd.Timestamp("2021-01-01 05:00:00")
        )
    )


def test_onset_detection_is_invariant_to_episode_row_order() -> None:
    episodes = pd.DataFrame(
        {
            "start": pd.to_datetime(
                ["2021-01-01 04:00:00", "2021-01-01 02:00:00"]
            )
        }
    )
    onset = pd.Timestamp("2021-01-01 01:00:00")
    assert first_episode_start_at_or_after(episodes, onset) == pd.Timestamp(
        "2021-01-01 02:00:00"
    )


def test_interval_validation_rejects_reversed_bounds() -> None:
    with pytest.raises(ValueError, match="ends before"):
        LabelInterval(
            name="bad",
            start=pd.Timestamp("2021-01-02"),
            end=pd.Timestamp("2021-01-01"),
            provenance="test",
            independence="test",
        )


def test_event_matching_is_order_invariant() -> None:
    events = pd.DataFrame(
        {
            "event_id": ["b", "a"],
            "start": pd.to_datetime(["2023-06-15 01:00", "2023-06-15 00:00"]),
            "end": pd.to_datetime(["2023-06-15 01:01", "2023-06-15 00:01"]),
        }
    )
    detections = merge_detection_times(
        pd.to_datetime(
            ["2023-06-15 01:00:30", "2023-06-15 00:00:30", "2023-06-15 00:00:50"]
        ),
        merge_gap_seconds=60,
    )
    matched_events, matched_detections = match_event_intervals(
        events.sample(frac=1, random_state=1),
        detections.sample(frac=1, random_state=2),
        tolerance_seconds=60,
    )
    assert matched_events["matched"].all()
    assert matched_detections["matched"].all()
    assert np.array_equal(matched_events["start"].to_numpy(), np.sort(events["start"].to_numpy()))


def test_detection_merge_gap_is_strict() -> None:
    detections = merge_detection_times(
        pd.to_datetime(
            ["2023-06-15 00:00:00", "2023-06-15 00:00:59", "2023-06-15 00:01:59"]
        ),
        merge_gap_seconds=60,
    )
    assert len(detections) == 2
    assert detections["n_windows"].tolist() == [2, 1]


def test_one_to_one_event_matching_is_order_invariant_and_unique() -> None:
    events = pd.DataFrame(
        {
            "start": pd.to_datetime(["2023-06-15 00:00:00", "2023-06-15 00:00:40"]),
            "end": pd.to_datetime(["2023-06-15 00:00:10", "2023-06-15 00:00:50"]),
        }
    )
    detections = pd.DataFrame(
        {
            "start": pd.to_datetime(["2023-06-15 00:00:45", "2023-06-15 00:00:05"]),
            "end": pd.to_datetime(["2023-06-15 00:00:45", "2023-06-15 00:00:05"]),
            "decision_time": pd.to_datetime(
                ["2023-06-15 00:01:10.600", "2023-06-15 00:00:30.600"]
            ),
        }
    )
    matched_events, matched_detections = match_event_intervals_one_to_one(
        events.sample(frac=1, random_state=4),
        detections.sample(frac=1, random_state=5),
        tolerance_seconds=60,
    )
    assert matched_events["matched"].all()
    assert matched_detections["matched"].all()
    assert matched_events["matched_detection_id"].nunique() == 2
    assert matched_events["latency_seconds"].tolist() == [5.0, 5.0]
    assert matched_events["support_start_offset_seconds"].tolist() == [5.0, 5.0]
    assert matched_events["first_window_completion_offset_seconds"].tolist() == [30.6, 30.6]


def test_one_to_one_matching_maximizes_cardinality_before_latency() -> None:
    events = pd.DataFrame(
        {
            "start": pd.to_datetime(["2023-06-15 00:00:00", "2023-06-15 00:01:00"]),
            "end": pd.to_datetime(["2023-06-15 00:00:00", "2023-06-15 00:01:00"]),
        }
    )
    detections = pd.DataFrame(
        {
            "start": pd.to_datetime(["2023-06-14 23:59:10", "2023-06-15 00:00:40"]),
            "end": pd.to_datetime(["2023-06-14 23:59:10", "2023-06-15 00:00:40"]),
        }
    )
    matched_events, matched_detections = match_event_intervals_one_to_one(
        events, detections, tolerance_seconds=60
    )
    assert matched_events["matched"].all()
    assert matched_detections["matched"].all()
    assert matched_events["matched_detection_id"].tolist() == [0, 1]
