from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from das_geohazard.evaluation_audit import (
    collapse_to_unique_timestamps,
    iter_purged_time_blocks,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load(
    (ROOT / "configs" / "engineering_geology_revision.yaml").read_text(
        encoding="utf-8"
    )
)
REPORT = ROOT / CONFIG["revision"]["output_root"]


def _read(name: str, **kwargs: object) -> pd.DataFrame:
    return pd.read_csv(REPORT / name, **kwargs)


def test_hollin_timestamp_invariance_counts_and_purge() -> None:
    metadata = pd.read_csv(
        ROOT / CONFIG["hollin_hill"]["sequence_metadata_csv"],
        parse_dates=["window_start", "window_end"],
    )
    invariant = [
        "phase",
        "target",
        "rainfall_mm_30min",
        "rain_1h_mm",
        "rain_6h_mm",
        "rain_24h_mm",
    ]
    collapsed = collapse_to_unique_timestamps(
        metadata,
        timestamp_column="window_end",
        invariant_columns=invariant,
    )
    assert len(metadata) == 5064
    assert len(collapsed) == 844
    assert metadata.groupby("window_end").size().eq(6).all()

    blocks = list(
        iter_purged_time_blocks(
            collapsed,
            timestamp_column="window_end",
            block_hours=6,
            purge_minutes=30,
        )
    )
    assert len(blocks) == 13
    purge = pd.Timedelta(minutes=30)
    for block in blocks:
        train_times = collapsed.iloc[block.train_index]["window_end"]
        assert (
            (train_times < block.test_start - purge)
            | (train_times >= block.test_end + purge)
        ).all()

    counts = _read("table_1_hollin_independence_counts.csv").iloc[0]
    assert int(counts["events"]) == 1
    assert int(counts["storms"]) == 1
    assert int(counts["train_test_timestamp_overlap"]) == 844
    assert float(counts["successive_sequence_overlap_fraction"]) == pytest.approx(5 / 6)

    support = _read("hollin_block_support.csv")
    assert set(support["purge_minutes"].astype(int)) == {30, 360, 1440}
    assert support.groupby("purge_minutes").size().eq(13).all()
    assert support["removes_endpoint_and_sequence_overlap"].astype(bool).all()
    assert support.groupby("purge_minutes")["test_has_both_classes"].sum().eq(2).all()
    support_24h = support[support["purge_minutes"] == 1440]
    assert support_24h["removes_full_24h_rainfall_support_overlap"].astype(bool).all()
    assert int(support_24h["train_has_both_classes"].sum()) == 7


def test_hollin_causal_outputs_are_strictly_temporal() -> None:
    rain_start = pd.Timestamp(CONFIG["hollin_hill"]["rainfall_start"])
    timeline = _read(
        "hollin_causal_replay_timeline.csv",
        parse_dates=["timestamp", "score_timestamp", "latest_input_timestamp"],
    )
    assert timeline["timestamp"].is_unique
    assert (timeline["score_timestamp"] == timeline["timestamp"]).all()
    assert (timeline["latest_input_timestamp"] <= timeline["timestamp"]).all()

    normalization = _read(
        "hollin_pre_rain_normalization.csv",
        parse_dates=["calibration_end_exclusive", "maximum_calibration_input_time"],
    )
    thresholds = _read(
        "hollin_fixed_thresholds.csv",
        parse_dates=[
            "calibration_start",
            "calibration_end_exclusive",
            "normalization_fit_end_exclusive",
            "background_holdout_start",
            "background_holdout_end_exclusive",
            "maximum_calibration_input_time",
        ],
    )
    for frame in (normalization, thresholds):
        assert not frame["uses_post_rain_data"].astype(bool).any()
        assert (frame["calibration_end_exclusive"] <= rain_start).all()
        assert (frame["maximum_calibration_input_time"] < rain_start).all()
    assert thresholds["calibration_role"].eq("threshold_calibration").all()
    assert (
        thresholds["normalization_fit_end_exclusive"] <= thresholds["calibration_start"]
    ).all()
    assert (
        thresholds["calibration_end_exclusive"] <= thresholds["background_holdout_start"]
    ).all()
    assert (thresholds["background_holdout_end_exclusive"] <= rain_start).all()

    provenance = _read(
        "hollin_label_provenance.csv",
        parse_dates=["interval_start", "point_anchor", "interval_end"],
    ).set_index("target_id")
    assert (provenance["interval_start"] <= provenance["point_anchor"]).all()
    assert (provenance["point_anchor"] <= provenance["interval_end"]).all()

    outcomes = _read("table_3_hollin_causal_replay.csv")
    detection = outcomes[outcomes["task"] == "onset_detection"].copy()
    assert detection["estimand_label"].eq(
        "first_new_persisted_alert_episode_start_at_or_after_onset_single_event"
    ).all()
    assert not detection["pre_onset_alert_counted_as_detection"].astype(bool).any()
    for _, row in detection.iterrows():
        target = provenance.loc[row["target"]]
        for suffix, anchor in (
            ("interval_start", target["interval_start"]),
            ("point_anchor", target["point_anchor"]),
            ("interval_end", target["interval_end"]),
        ):
            detected = pd.to_datetime(row[f"detection_if_{suffix}"], errors="coerce")
            if not pd.isna(detected):
                assert detected >= anchor
            if bool(row[f"pre_onset_episode_active_if_{suffix}"]):
                assert detected > anchor

    horizons = outcomes[outcomes["task"] == "rupture_horizon_occupancy"]
    assert set(horizons["horizon_hours"].astype(int)) == {1, 3, 6, 12}
    assert np.allclose(horizons["horizon_occupancy_point_anchor"], 0.0)
    assert np.allclose(horizons["horizon_occupancy_scenario_min"], 0.0)
    assert horizons["horizon_occupancy_scenario_max"].gt(0).all()
    assert not horizons["horizon_occupancy_guaranteed_nonzero"].astype(bool).any()
    assert horizons["horizon_occupancy_possible_nonzero"].astype(bool).all()
    assert horizons["horizon_scenarios_evaluated"].eq(241).all()

    state_summary = _read(
        "hollin_interval_state_summary.csv",
        parse_dates=[
            "onset_scenario_start",
            "onset_scenario_end",
            "active_episode_start",
            "next_new_episode_start",
        ],
    )
    rupture_states = state_summary[
        state_summary["target"] == "rupture_zone_triggering"
    ]
    assert len(rupture_states) == 4
    assert set(rupture_states["timing_state"]) == {
        "awaiting_new_episode",
        "pre_existing_episode_at_onset",
    }
    assert not rupture_states[
        "pre_existing_episode_counted_as_detection"
    ].astype(bool).any()
    for _, level_states in rupture_states.groupby("level"):
        assert len(level_states) == 2
        awaiting = level_states[
            level_states["timing_state"] == "awaiting_new_episode"
        ].iloc[0]
        active = level_states[
            level_states["timing_state"] == "pre_existing_episode_at_onset"
        ].iloc[0]
        assert awaiting["onset_scenario_end"] < active["onset_scenario_start"]
        assert float(awaiting["next_new_episode_latency_min_h"]) < 0.01
        assert float(active["pre_existing_burden_max_h"]) > 0

    summary = json.loads(
        (REPORT / "hollin_causal_replay_summary.json").read_text(encoding="utf-8")
    )
    assert summary["onset_detection_requires_new_episode_start"] is True
    assert summary["fixed_persistence_declaration_delay_seconds"] == pytest.approx(120.0)
    assert summary["operational_state_and_detection_latency_use_declaration_time"] is True
    assert summary["post_rain_monitored_hours"] == pytest.approx(48.3)
    assert summary["normalization_threshold_and_background_are_sequential"] is True
    assert summary["background_holdout_watch_alert_hours"] == pytest.approx(0.0)
    assert summary["background_holdout_high_alert_hours"] == pytest.approx(0.0)

    calibration = _read("hollin_calibration_order_statistics.csv")
    assert calibration["quantile_method"].eq("numpy_linear_Hyndman_Fan_type_7").all()
    assert calibration["effective_sample_size_approx"].between(0, 480).all()
    assert calibration.loc[
        calibration["quantile"] == 0.999, "supported_as_primary_operating_point"
    ].eq(False).all()
    q995 = calibration[calibration["quantile"] == 0.995].iloc[0]
    assert float(q995["effective_sample_size_approx"]) == pytest.approx(
        14.65323804249367
    )
    assert int(q995["lower_order_rank_from_largest"]) == 4
    assert int(q995["upper_order_rank_from_largest"]) == 3
    assert int(q995["empirical_rows_at_or_above_threshold"]) == 3
    assert int(q995["exceedance_clusters"]) == 2
    assert int(q995["maximum_exceedance_cluster_rows"]) == 2
    assert q995["ess_interpretation"] == (
        "score-series dependence diagnostic, not extreme-quantile effective sample size"
    )

    episodes = _read(
        "hollin_alert_episodes.csv",
        parse_dates=["start", "run_onset", "declaration_time"],
    )
    assert (episodes["start"] == episodes["declaration_time"]).all()
    assert (
        (episodes["declaration_time"] - episodes["run_onset"]).dt.total_seconds()
        == 120
    ).all()
    assert episodes["operational_state_begins_at_declaration"].astype(bool).all()

    pareto = _read("hollin_alert_pareto_surface.csv")
    assert np.allclose(
        pareto["persistence_declaration_delay_seconds"],
        (pareto["persistence_steps"] - 1) * 30,
    )
    assert pareto.loc[
        pareto["persistence_steps"] == 20,
        "persistence_declaration_delay_seconds",
    ].eq(570).all()
    assert pareto["detection_time_semantics"].eq(
        "persistence_declaration_time_not_run_onset"
    ).all()

    continuous = _read(
        "hollin_continuous_onset_sensitivity.csv", parse_dates=["possible_onset_time"]
    )
    assert not continuous["pre_existing_alert_counted_as_detection"].astype(bool).any()
    assert continuous["scenario_grid_not_probability_distribution"].astype(bool).all()
    for target, rows in continuous.groupby("target"):
        interval = provenance.loc[target]
        assert rows["possible_onset_time"].min() == interval["interval_start"]
        assert rows["possible_onset_time"].max() == interval["interval_end"]

    saa = _read("hollin_shapearray_onset_sensitivity.csv")
    primary = saa[saa["analysis"] == "primary"]
    assert set(primary["mad_multiplier"].astype(int)) == {2, 3, 4}
    assert primary["aggregation"].eq("p90_of_fixed_sensor_vector_speeds").all()
    assert not primary["uses_post_rain_for_threshold"].astype(bool).any()
    sensor_velocity = _read("hollin_shapearray_sensor_velocity.csv")
    fixed_counts = sensor_velocity.groupby("lobe")["sensor_id"].nunique()
    assert fixed_counts.gt(1).all()


def test_hollin_availability_outputs_cover_targets_and_sensitivity() -> None:
    availability = _read("hollin_section_availability.csv", parse_dates=["timestamp"])
    assert availability["timestamp"].is_unique
    assert availability["score_available_sections"].min() >= 2
    assert availability["valid_section_ids"].notna().all()

    support = _read(
        "hollin_target_monitoring_support.csv",
        parse_dates=["window_start", "window_end_exclusive"],
    )
    required_windows = {
        "normalization_fit",
        "threshold_calibration",
        "background_holdout",
        "post_rain_replay",
        "rupture_zone_triggering:point_anchor:pre_6h",
    }
    assert required_windows.issubset(set(support["support_window"]))
    post = support[support["support_window"] == "post_rain_replay"].iloc[0]
    assert int(post["min_valid_sections"]) == 6
    assert float(post["complete_section_fraction"]) == pytest.approx(1.0)

    sensitivity = _read("hollin_top_two_availability_sensitivity.csv").set_index("variant")
    assert "fixed_complete_section_subset" in sensitivity.index
    assert sensitivity.loc["fixed_complete_section_subset", "status"] == "computed"
    assert sensitivity.loc[
        "conditional_null_by_valid_section_count", "status"
    ] == "identical_to_reported_when_valid_section_count_is_constant"


def test_hollin_normalization_transfer_is_paired_and_training_only() -> None:
    metrics = _read("hollin_normalization_transfer_sensitivity.csv")
    assert len(metrics) == 12
    assert set(metrics["seed"].astype(int)) == {42, 61, 101}
    assert set(metrics["normalization"]) == {
        "section_specific",
        "training_sections_pooled",
    }
    assert set(metrics["model"]) == {"sequence_cnn_gru", "sequence_cnn_gru_rain"}
    paired_devices = metrics.groupby(["seed", "model"])["device"].nunique()
    assert paired_devices.eq(1).all()
    transferred = metrics[metrics["normalization"] == "training_sections_pooled"]
    assert transferred["normalization_fit_sections"].eq("1|2|3|4").all()
    assert not transferred["uses_heldout_section_pre_event_values"].astype(bool).any()
    differences = _read("hollin_normalization_transfer_paired_differences.csv")
    assert len(differences) == 6
    assert differences.groupby("model")["seed"].nunique().eq(3).all()


def test_brienz_grouping_dates_events_and_bootstrap() -> None:
    split = _read(
        "brienz_split_protocol_audit.csv",
        parse_dates=["test_earliest_time", "test_latest_time"],
    ).set_index("protocol")
    for protocol in ("grouped_label_split", "published_date_split"):
        assert int(split.loc[protocol, "train_test_group_overlap"]) == 0
    date = split.loc["published_date_split"]
    assert date["test_earliest_time"] >= pd.Timestamp("2023-06-15")
    assert int(date["excluded_label_groups"]) == 1

    bootstrap = _read("brienz_calendar_day_bootstrap_2000.csv")
    assert len(bootstrap) == 2000
    assert bootstrap["sampled_calendar_days"].eq(16).all()
    assert bootstrap["cluster_unit"].eq("calendar_day").all()

    events = _read("brienz_radar_event_matches.csv")
    detections = _read(
        "brienz_detection_episodes.csv",
        parse_dates=["start", "support_start_time", "decision_time"],
    )
    assert len(events) == 97
    assert int(events["matched"].astype(bool).sum()) == 43
    assert len(detections) == 101
    assert int((~detections["matched"].astype(bool)).sum()) == 58
    matched_event_ids = detections.loc[
        detections["matched"].astype(bool), "matched_event_id"
    ]
    matched_detection_ids = events.loc[
        events["matched"].astype(bool), "matched_detection_id"
    ]
    assert matched_event_ids.is_unique
    assert matched_detection_ids.is_unique
    assert (detections["support_start_time"] == detections["start"]).all()
    assert np.allclose(
        (detections["decision_time"] - detections["support_start_time"]).dt.total_seconds(),
        25.6,
    )
    matched_events = events[events["matched"].astype(bool)]
    assert np.allclose(
        matched_events["first_window_completion_offset_seconds"]
        - matched_events["support_start_offset_seconds"],
        25.6,
    )

    table = _read("table_4_brienz_event_results.csv")
    overall = table[(table["stratum_type"] == "overall") & (table["stratum"] == "all")].iloc[0]
    assert int(overall["matched_detection_episodes"]) == 43
    assert float(overall["observed_radar_event_match_fraction"]) == pytest.approx(43 / 97)
    assert float(overall["das_episode_radar_confirmation_fraction"]) == pytest.approx(43 / 101)
    assert float(overall["support_start_offset_median_seconds"]) == pytest.approx(-10.28)
    assert float(overall["first_window_completion_offset_median_seconds"]) == pytest.approx(15.32)
    assert "event_episode_f1" not in table.columns

    sensitivity = _read("brienz_event_matching_sensitivity.csv")
    assert len(sensitivity) == 108
    strict = sensitivity[
        (sensitivity["probability_threshold"] == 0.75)
        & (sensitivity["merge_gap_seconds"] == 60)
        & (sensitivity["match_tolerance_seconds"] == 60)
        & (sensitivity["matching_mode"] == "one_to_one")
        & (sensitivity["june15_policy"] == "strict_no_adjustment")
    ].iloc[0]
    assert int(strict["matched_radar_events"]) == 43
    assert int(strict["matched_detection_episodes"]) == 43
    assert float(strict["das_episode_radar_confirmation_fraction"]) == pytest.approx(43 / 101)

    leave_one_day = _read("brienz_leave_one_day_out.csv", parse_dates=["excluded_calendar_day"])
    assert len(leave_one_day) == 16
    assert {
        "detection_episodes",
        "radar_confirmed_detection_episodes",
        "das_episode_radar_confirmation_fraction",
    }.issubset(leave_one_day.columns)
    june15 = leave_one_day[
        leave_one_day["excluded_calendar_day"] == pd.Timestamp("2023-06-15")
    ].iloc[0]
    assert float(june15["excluded_day_event_fraction"]) > 0.5

    paired = _read("brienz_paired_augmentation_audit.csv")
    assert paired["seed"].nunique() == 10
    assert paired.groupby("seed").size().eq(5).all()
    assert paired["same_test_rows_within_seed"].astype(bool).all()
    assert paired["same_partition_across_repetitions"].astype(bool).all()
    assert paired["partition_seed"].nunique() == 1
    assert int(paired["partition_seed"].iloc[0]) == 20260712
    assert paired["partition_stratified_by_class"].astype(bool).all()
    assert paired["evaluation_view_index"].eq(0).all()
    assert paired["evaluation_view_selection"].eq(
        "first_released_view_per_test_group"
    ).all()
    assert paired["hyperparameters_fixed_before_evaluation"].astype(bool).all()
    assert set(paired["sibling_views_per_test_group"].astype(int)) == {0, 1, 5, 14}
    exposed = paired[paired["protocol"] == "sibling_views_exposed_full"]
    size_matched = paired[
        paired["protocol"].isin(
            [
                "sibling_views_exposed_size_matched",
                "sibling_views_exposed_size_matched_5",
                "sibling_views_exposed_size_matched_14",
            ]
        )
    ]
    heldout = paired[paired["protocol"] == "held_out_groups"]
    assert exposed["sibling_view_overlap"].gt(0).all()
    assert size_matched["sibling_view_overlap"].gt(0).all()
    assert heldout["sibling_view_overlap"].eq(0).all()
    assert size_matched["size_matched_to_heldout_groups"].astype(bool).all()
    assert size_matched["training_class_counts_matched_to_heldout"].astype(bool).all()
    assert size_matched["train_rows"].eq(16770).all()
    assert heldout["train_rows"].eq(16770).all()
    for column, expected in (
        ("train_c0", 8910),
        ("train_c1", 1380),
        ("train_c2", 4320),
        ("train_c3", 2160),
    ):
        assert size_matched[column].eq(expected).all()
        assert heldout[column].eq(expected).all()
    for column in ("recall_c0", "recall_c1", "recall_c2", "recall_c3"):
        assert paired[column].between(0, 1).all()

    paired_differences = _read("brienz_paired_augmentation_differences.csv")
    assert len(paired_differences) == 40
    assert paired_differences.groupby("comparison")["seed"].nunique().eq(10).all()
    assert paired_differences["test_rows_identical"].astype(bool).all()
    assert paired_differences[
        "random_seeds_are_algorithmic_repetitions_not_scientific_replicates"
    ].astype(bool).all()
    assert paired_differences["same_partition_across_repetitions"].astype(bool).all()

    partition_audit = _read("brienz_partition_robustness_audit.csv")
    assert len(partition_audit) == 150
    assert partition_audit["partition_seed"].nunique() == 10
    assert partition_audit["removal_draw"].nunique() == 3
    assert partition_audit.groupby(["partition_seed", "removal_draw"]).size().eq(5).all()
    assert partition_audit.groupby("partition_seed")["test_groups"].nunique().eq(1).all()
    assert partition_audit["model_seed"].nunique() == 1
    assert partition_audit["randomness_varied"].eq(
        "partition_and_class_matched_removal"
    ).all()
    partition_differences = _read("brienz_partition_robustness_differences.csv")
    assert len(partition_differences) == 120
    assert partition_differences["partition_seed"].nunique() == 10
    partition_summary = _read("brienz_partition_robustness_summary.csv").set_index(
        "exposed_protocol"
    )
    assert len(partition_summary) == 4
    assert partition_summary["partitions"].eq(10).all()
    assert partition_summary.loc[
        "sibling_views_exposed_full", "partitions_with_positive_difference_fraction"
    ] == pytest.approx(1.0)
    assert partition_summary.loc[
        "sibling_views_exposed_size_matched_1",
        "partitions_with_positive_difference_fraction",
    ] == pytest.approx(0.9)

    temporal_draws = _read("brienz_temporal_null_5000.csv")
    assert len(temporal_draws) == 40000
    assert temporal_draws.groupby(["policy", "stratum"]).size().eq(5000).all()
    temporal_summary = _read("brienz_temporal_null_summary.csv")
    assert len(temporal_summary) == 8
    assert temporal_summary["episode_count_preserved"].astype(bool).all()
    assert temporal_summary["episode_duration_preserved"].astype(bool).all()
    assert temporal_summary["within_day_relative_spacing_preserved"].astype(bool).all()
    null_all = temporal_summary[
        (temporal_summary["policy"] == "all_test_days")
        & (temporal_summary["stratum"] == "all")
    ].iloc[0]
    assert int(null_all["observed_matched_radar_events"]) == 43
    assert float(null_all["null_matched_events_median"]) == pytest.approx(14)
    assert float(null_all["null_matched_events_q025"]) == pytest.approx(8)
    assert float(null_all["null_matched_events_q975"]) == pytest.approx(20)
    null_excluding = temporal_summary[
        (temporal_summary["policy"] == "excluding_2023_06_15")
        & (temporal_summary["stratum"] == "all")
    ].iloc[0]
    assert int(null_excluding["observed_matched_radar_events"]) == 9
    assert float(null_excluding["null_matched_events_median"]) == pytest.approx(0)

    information_flow = _read("brienz_information_flow.csv")
    assert len(information_flow) == 6
    released = information_flow[
        information_flow["stage"] == "released_augmented_feature_table"
    ].iloc[0]
    assert released["dimensions"] == "1491_groups_by_15_views_by_14336_features"
    assert "unresolved" in released["exposure_status"]

    ladder = _read("brienz_published_protocol_reconciliation.csv").set_index("step")
    assert list(ladder.index) == [
        "published_article_report",
        "released_notebook_automatic_stage_rerun",
        "future_date_restriction",
        "episode_merging_and_optimal_assignment",
        "strict_primary_audit",
    ]
    notebook = ladder.loc["released_notebook_automatic_stage_rerun"]
    article = ladder.loc["published_article_report"]
    assert int(notebook["radar_events"]) == 727
    assert int(notebook["das_detections"]) == 993
    assert int(notebook["matched_radar_events"]) == 295
    assert float(
        notebook["das_radar_confirmation_fraction"]
    ) == pytest.approx(896 / 993)
    assert int(article["automatic_radar_or_day_rule_hits"]) == 896
    assert int(article["manual_das_confirmations_added"]) == 54
    assert float(article["das_radar_confirmation_fraction"]) == pytest.approx(950 / 993)

    episode_protocol = json.loads(
        (REPORT / "brienz_episode_protocol.json").read_text(encoding="utf-8")
    )
    assert episode_protocol["classification_window_seconds"] == pytest.approx(25.6)
    assert episode_protocol["released_output_stride_seconds"] == pytest.approx(20.48)
    assert "strictly less than 60 s" in episode_protocol["episode_merge_rule"]
    assert "start-to-start" in episode_protocol["episode_merge_rule"]
    assert "Maximum-cardinality" in episode_protocol["assignment_rule"]
    assert "boundary distance" in episode_protocol["assignment_rule"]
    assert episode_protocol["sensitivity_surface"]["total_settings"] == 108
    assert episode_protocol["june15_adjustment_primary"] is False


def test_physical_ablation_reports_every_paired_seed() -> None:
    seeds = _read("supplementary_physical_ablation_seed_metrics.csv")
    assert len(seeds) == 40
    grouped = seeds.groupby(["representation", "normalization"])["seed"]
    assert grouped.nunique().eq(10).all()
    seed_sets = [set(values) for _, values in grouped]
    assert all(values == seed_sets[0] for values in seed_sets[1:])
    assert pd.to_datetime(seeds["fit_end_exclusive"]).lt(
        pd.Timestamp(CONFIG["hollin_hill"]["rainfall_start"])
    ).all()
    assert pd.to_datetime(seeds["threshold_calibration_max_time"]).lt(
        pd.Timestamp(CONFIG["hollin_hill"]["rainfall_start"])
    ).all()
    assert not seeds["pre_onset_alert_counted_as_detection"].astype(bool).any()
