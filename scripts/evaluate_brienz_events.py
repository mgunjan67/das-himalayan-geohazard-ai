from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
import typer
import yaml

from das_geohazard.evaluation_audit import (
    match_event_intervals,
    match_event_intervals_one_to_one,
    merge_detection_times,
)

app = typer.Typer(add_completion=False)


def _read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else Path.cwd() / value


def _prediction_times(n_predictions: int) -> pd.DatetimeIndex:
    segment_samples = 512.0
    sampling_hz = 20.0
    windows_per_input_file = 400
    stride_seconds = (segment_samples / 1.25) / sampling_hz
    first_input_file_time = datetime.strptime(
        "2023-05-16 15:06:11.520000", "%Y-%m-%d %H:%M:%S.%f"
    )
    start = first_input_file_time - timedelta(
        seconds=(windows_per_input_file - 1) * stride_seconds
    )
    return pd.date_range(start, periods=n_predictions, freq=pd.Timedelta(seconds=stride_seconds))


def _compact_features(
    path: Path,
    cache: Path,
    *,
    n_groups: int,
    views_per_label: int,
    frequency_rows: int,
    channel_blocks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cache.exists():
        stored = np.load(cache, allow_pickle=False)
        compact = stored["compact"].astype(np.float32, copy=False)
        labels = stored["labels"].astype(np.int64, copy=False)
        group_id = stored["group_id"].astype(np.int64, copy=False)
        if len(compact) == n_groups * views_per_label:
            return compact, labels, group_id
    stored = np.load(path, allow_pickle=False)
    raw = stored["features"]
    labels = stored["labels"].astype(np.int64, copy=False)
    expected_rows = n_groups * views_per_label
    if raw.shape[0] != expected_rows or len(labels) != expected_rows:
        raise ValueError("Brienz augmented rows do not equal labels x views_per_label.")
    if raw.shape[1] % frequency_rows:
        raise ValueError("Brienz feature width is incompatible with the configured frequency rows.")
    channels = raw.shape[1] // frequency_rows
    if channels % channel_blocks:
        raise ValueError("Brienz feature channels are incompatible with compact blocks.")
    block_width = channels // channel_blocks
    shaped = raw.reshape(expected_rows, frequency_rows, channel_blocks, block_width)
    block_mean = shaped.mean(axis=-1)
    block_rms = np.sqrt(np.mean(np.square(shaped), axis=-1))
    compact = np.concatenate([block_mean, block_rms], axis=2).reshape(expected_rows, -1)
    compact = compact.astype(np.float32)
    group_id = np.repeat(np.arange(n_groups, dtype=np.int64), views_per_label)
    grouped_labels = labels.reshape(n_groups, views_per_label)
    if not (grouped_labels == grouped_labels[:, :1]).all():
        raise ValueError("Augmented views are not contiguous label-homogeneous groups.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, compact=compact, labels=labels, group_id=group_id)
    return compact, labels, group_id


def _split_indices(
    labels_csv: pd.DataFrame,
    view_labels: np.ndarray,
    group_id: np.ndarray,
    config: dict[str, Any],
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    brienz = config["brienz"]
    audit = brienz["split_audit"]
    seed = int(audit["random_seed"])
    all_indices = np.arange(len(view_labels))
    naive_train, naive_test = train_test_split(
        all_indices,
        test_size=float(audit["test_fraction"]),
        random_state=seed,
        stratify=view_labels,
    )
    group_indices = np.arange(len(labels_csv))
    grouped_train_ids, grouped_test_ids = train_test_split(
        group_indices,
        test_size=float(audit["test_fraction"]),
        random_state=seed,
        stratify=labels_csv["label"].to_numpy(),
    )
    grouped_train = np.flatnonzero(np.isin(group_id, grouped_train_ids))
    grouped_test = np.flatnonzero(np.isin(group_id, grouped_test_ids))
    group_times = pd.to_datetime(labels_csv["time"])
    date_train_ids = group_indices[
        (group_times >= pd.Timestamp(brienz["train_start"]))
        & (group_times < pd.Timestamp(brienz["train_end_exclusive"]))
    ]
    date_test_ids = group_indices[
        (group_times >= pd.Timestamp(brienz["test_start"]))
        & (group_times < pd.Timestamp(brienz["test_end_exclusive"]))
    ]
    date_train = np.flatnonzero(np.isin(group_id, date_train_ids))
    date_test = np.flatnonzero(np.isin(group_id, date_test_ids))
    if not len(date_train) or not len(date_test):
        raise ValueError("Published Brienz date split has an empty side.")
    if (group_times.iloc[np.unique(group_id[date_test])] < pd.Timestamp(brienz["test_start"])).any():
        raise ValueError("A Brienz published-date test label predates June 15.")
    return [
        ("naive_augmented_view_split", naive_train, naive_test),
        ("grouped_label_split", grouped_train, grouped_test),
        ("published_date_split", date_train, date_test),
    ]


def _classification_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = probability.argmax(axis=1)
    c2_truth = (truth == 2).astype(int)
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "c2_average_precision": float(average_precision_score(c2_truth, probability[:, 2])),
    }


def _run_split_audit(
    compact: np.ndarray,
    view_labels: np.ndarray,
    group_id: np.ndarray,
    labels_csv: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    audit = config["brienz"]["split_audit"]
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for protocol, train_index, test_index in _split_indices(
        labels_csv, view_labels, group_id, config
    ):
        model = ExtraTreesClassifier(
            n_estimators=int(audit["trees"]),
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=int(audit["random_seed"]),
            n_jobs=-1,
        )
        model.fit(compact[train_index], view_labels[train_index])
        probability = model.predict_proba(compact[test_index])
        view_metric = _classification_metrics(view_labels[test_index], probability)
        test_frame = pd.DataFrame(
            {
                "row_index": test_index,
                "group_id": group_id[test_index],
                "label": view_labels[test_index],
            }
        )
        for class_index in range(4):
            test_frame[f"probability_c{class_index}"] = probability[:, class_index]
        group_probability = (
            test_frame.groupby("group_id")[[f"probability_c{i}" for i in range(4)]]
            .mean()
            .sort_index()
        )
        group_truth = labels_csv.loc[group_probability.index, "label"].to_numpy(int)
        group_metric = _classification_metrics(group_truth, group_probability.to_numpy())
        train_groups = np.unique(group_id[train_index])
        test_groups = np.unique(group_id[test_index])
        overlap = np.intersect1d(train_groups, test_groups)
        included_groups = np.union1d(train_groups, test_groups)
        metric_rows.append(
            {
                "protocol": protocol,
                "train_rows": int(len(train_index)),
                "test_rows": int(len(test_index)),
                "train_label_groups": int(len(train_groups)),
                "test_label_groups": int(len(test_groups)),
                "train_test_group_overlap": int(len(overlap)),
                "excluded_label_groups": int(len(labels_csv) - len(included_groups)),
                "test_earliest_time": labels_csv.loc[test_groups, "time"].min(),
                "test_latest_time": labels_csv.loc[test_groups, "time"].max(),
                "view_accuracy": view_metric["accuracy"],
                "view_balanced_accuracy": view_metric["balanced_accuracy"],
                "view_macro_f1": view_metric["macro_f1"],
                "view_c2_average_precision": view_metric["c2_average_precision"],
                "group_accuracy": group_metric["accuracy"],
                "group_balanced_accuracy": group_metric["balanced_accuracy"],
                "group_macro_f1": group_metric["macro_f1"],
                "group_c2_average_precision": group_metric["c2_average_precision"],
                "estimand_label": (
                    "augmented_view_interpolation"
                    if protocol == "naive_augmented_view_split"
                    else "held_out_label_group_interpolation"
                    if protocol == "grouped_label_split"
                    else "future_date_label_group_generalization"
                ),
            }
        )
        for group, row in group_probability.iterrows():
            prediction_rows.append(
                {
                    "protocol": protocol,
                    "group_id": int(group),
                    "time": labels_csv.loc[group, "time"],
                    "label": int(labels_csv.loc[group, "label"]),
                    **{f"probability_c{i}": float(row[f"probability_c{i}"]) for i in range(4)},
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def _paired_augmentation_audit(
    compact: np.ndarray,
    view_labels: np.ndarray,
    group_id: np.ndarray,
    labels_csv: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Compare sibling-view exposure on identical held-out groups and rows."""

    audit = config["brienz"]["split_audit"]
    groups = np.arange(len(labels_csv))
    partition_seed = int(audit["random_seed"])
    train_groups, test_groups = train_test_split(
        groups,
        test_size=float(audit["test_fraction"]),
        random_state=partition_seed,
        stratify=labels_csv["label"].to_numpy(int),
    )
    evaluation_view_index = 0
    fixed_test = np.array(
        [np.flatnonzero(group_id == group)[evaluation_view_index] for group in test_groups],
        dtype=int,
    )
    heldout_train = np.flatnonzero(np.isin(group_id, train_groups))
    full_exposure = np.setdiff1d(np.arange(len(group_id)), fixed_test)
    dose_values = [int(value) for value in audit.get("sibling_dose_response", [1, 5, 14])]
    if any(value < 1 or value >= int(audit["views_per_label"]) for value in dose_values):
        raise ValueError("Sibling doses must be between 1 and views_per_label - 1.")

    # Fix both the partition and class-matched replacement samples before the
    # model-seed loop. The ten repetitions then vary only ExtraTrees randomness.
    removal_rng = np.random.default_rng(partition_seed + 1)
    class_permutations = {
        class_index: removal_rng.permutation(
            heldout_train[view_labels[heldout_train] == class_index]
        )
        for class_index in range(4)
    }
    exposure_by_dose: dict[int, np.ndarray] = {}
    for dose in dose_values:
        sibling_rows = np.concatenate(
            [np.flatnonzero(group_id == group)[1 : dose + 1] for group in test_groups]
        ).astype(int)
        removed_rows: list[int] = []
        for class_index in range(4):
            needed = int((view_labels[sibling_rows] == class_index).sum())
            candidates = class_permutations[class_index]
            if needed > len(candidates):
                raise ValueError("Insufficient class-matched rows for sibling-dose control.")
            removed_rows.extend(candidates[:needed].astype(int).tolist())
        exposure_by_dose[dose] = np.concatenate(
            [np.setdiff1d(heldout_train, np.asarray(removed_rows, dtype=int)), sibling_rows]
        )

    rows: list[dict[str, object]] = []
    for seed_value in audit["paired_seeds"]:
        seed = int(seed_value)
        protocols = {
            "sibling_views_exposed_full": full_exposure,
            "held_out_groups": heldout_train,
        }
        for dose, train_index in exposure_by_dose.items():
            name = (
                "sibling_views_exposed_size_matched"
                if dose == 1
                else f"sibling_views_exposed_size_matched_{dose}"
            )
            protocols[name] = train_index
        for protocol, train_index in protocols.items():
            dose = (
                int(audit["views_per_label"]) - 1
                if protocol == "sibling_views_exposed_full"
                else 0
                if protocol == "held_out_groups"
                else 1
                if protocol == "sibling_views_exposed_size_matched"
                else int(protocol.rsplit("_", 1)[-1])
            )
            model = ExtraTreesClassifier(
                n_estimators=int(audit["trees"]),
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )
            model.fit(compact[train_index], view_labels[train_index])
            probability = model.predict_proba(compact[fixed_test])
            truth = view_labels[fixed_test]
            prediction = probability.argmax(axis=1)
            recalls = recall_score(
                truth, prediction, labels=[0, 1, 2, 3], average=None, zero_division=0
            )
            matrix = confusion_matrix(truth, prediction, labels=[0, 1, 2, 3])
            rows.append(
                {
                    "seed": seed,
                    "protocol": protocol,
                    "train_rows": int(len(train_index)),
                    "test_rows": int(len(fixed_test)),
                    "test_groups": int(len(test_groups)),
                    "test_c0": int((truth == 0).sum()),
                    "test_c1": int((truth == 1).sum()),
                    "test_c2": int((truth == 2).sum()),
                    "test_c3": int((truth == 3).sum()),
                    "train_c0": int((view_labels[train_index] == 0).sum()),
                    "train_c1": int((view_labels[train_index] == 1).sum()),
                    "train_c2": int((view_labels[train_index] == 2).sum()),
                    "train_c3": int((view_labels[train_index] == 3).sum()),
                    **_classification_metrics(truth, probability),
                    **{f"recall_c{index}": float(value) for index, value in enumerate(recalls)},
                    "confusion_matrix_c0_to_c3": "|".join(map(str, matrix.ravel())),
                    "same_test_rows_within_seed": True,
                    "same_partition_across_repetitions": True,
                    "partition_seed": partition_seed,
                    "partition_stratified_by_class": True,
                    "evaluation_view_index": evaluation_view_index,
                    "evaluation_view_selection": "first_released_view_per_test_group",
                    "class_matched_replacement_sampling": "fixed_without_replacement_before_model_seed_loop",
                    "hyperparameters_fixed_before_evaluation": True,
                    "sibling_views_per_test_group": dose,
                    "sibling_view_overlap": int(len(test_groups))
                    if protocol.startswith("sibling_views_exposed")
                    else 0,
                    "size_matched_to_heldout_groups": protocol
                    == "held_out_groups"
                    or protocol.startswith("sibling_views_exposed_size_matched"),
                    "training_class_counts_matched_to_heldout": protocol
                    == "held_out_groups"
                    or protocol.startswith("sibling_views_exposed_size_matched"),
                }
            )
    result = pd.DataFrame(rows)
    return result


def _paired_augmentation_differences(result: pd.DataFrame) -> pd.DataFrame:
    metrics = ["balanced_accuracy", "recall_c0", "recall_c1", "recall_c2", "recall_c3"]
    rows: list[dict[str, object]] = []
    exposed_protocols = [
        protocol
        for protocol in result["protocol"].drop_duplicates()
        if protocol.startswith("sibling_views_exposed")
    ]
    for exposed in exposed_protocols:
        for seed, group in result.groupby("seed", sort=True):
            baseline = group[group["protocol"] == "held_out_groups"].iloc[0]
            treatment = group[group["protocol"] == exposed].iloc[0]
            row: dict[str, object] = {
                "seed": int(seed),
                "comparison": f"{exposed}_minus_held_out_groups",
                "exposed_protocol": exposed,
                "baseline_protocol": "held_out_groups",
                "train_rows_exposed": int(treatment["train_rows"]),
                "train_rows_baseline": int(baseline["train_rows"]),
                "train_row_difference": int(treatment["train_rows"] - baseline["train_rows"]),
                "test_rows_identical": bool(treatment["test_rows"] == baseline["test_rows"]),
                "random_seeds_are_algorithmic_repetitions_not_scientific_replicates": True,
                "same_partition_across_repetitions": True,
                "sibling_views_per_test_group": int(treatment["sibling_views_per_test_group"]),
            }
            for metric in metrics:
                row[f"{metric}_exposed"] = float(treatment[metric])
                row[f"{metric}_baseline"] = float(baseline[metric])
                row[f"{metric}_paired_difference"] = float(
                    treatment[metric] - baseline[metric]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _fit_group_protocol(
    compact: np.ndarray,
    labels: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    *,
    trees: int,
    model_seed: int,
) -> dict[str, object]:
    model = ExtraTreesClassifier(
        n_estimators=trees,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=model_seed,
        n_jobs=-1,
    )
    model.fit(compact[train_index], labels[train_index])
    probability = model.predict_proba(compact[test_index])
    truth = labels[test_index]
    prediction = probability.argmax(axis=1)
    recalls = recall_score(
        truth, prediction, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    return {
        **_classification_metrics(truth, probability),
        **{f"recall_c{index}": float(value) for index, value in enumerate(recalls)},
    }


def _partition_robustness_audit(
    compact: np.ndarray,
    view_labels: np.ndarray,
    group_id: np.ndarray,
    labels_csv: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Vary grouped partitions and class-matched sibling replacement draws."""

    audit = config["brienz"]["split_audit"]
    groups = np.arange(len(labels_csv))
    group_labels = labels_csv["label"].to_numpy(int)
    dose_values = [int(value) for value in audit["sibling_dose_response"]]
    partition_seeds = [int(value) for value in audit["robustness_partition_seeds"]]
    removal_draws = int(audit["robustness_removal_draws"])
    model_seed = int(audit["robustness_model_seed"])
    trees = int(audit["trees"])
    rows: list[dict[str, object]] = []

    for partition_seed in partition_seeds:
        train_groups, test_groups = train_test_split(
            groups,
            test_size=float(audit["test_fraction"]),
            random_state=partition_seed,
            stratify=group_labels,
        )
        fixed_test = np.array(
            [np.flatnonzero(group_id == group)[0] for group in test_groups], dtype=int
        )
        heldout_train = np.flatnonzero(np.isin(group_id, train_groups))
        full_exposure = np.setdiff1d(np.arange(len(group_id)), fixed_test)
        fixed_metrics = {
            "held_out_groups": _fit_group_protocol(
                compact,
                view_labels,
                heldout_train,
                fixed_test,
                trees=trees,
                model_seed=model_seed,
            ),
            "sibling_views_exposed_full": _fit_group_protocol(
                compact,
                view_labels,
                full_exposure,
                fixed_test,
                trees=trees,
                model_seed=model_seed,
            ),
        }
        fixed_indices = {
            "held_out_groups": heldout_train,
            "sibling_views_exposed_full": full_exposure,
        }
        for removal_draw in range(removal_draws):
            removal_rng = np.random.default_rng(
                partition_seed + 10_000 * (removal_draw + 1)
            )
            class_permutations = {
                class_index: removal_rng.permutation(
                    heldout_train[view_labels[heldout_train] == class_index]
                )
                for class_index in range(4)
            }
            protocol_metrics = dict(fixed_metrics)
            protocol_indices = dict(fixed_indices)
            for dose in dose_values:
                sibling_rows = np.concatenate(
                    [
                        np.flatnonzero(group_id == group)[1 : dose + 1]
                        for group in test_groups
                    ]
                ).astype(int)
                removed_rows: list[int] = []
                for class_index in range(4):
                    needed = int((view_labels[sibling_rows] == class_index).sum())
                    candidates = class_permutations[class_index]
                    if needed > len(candidates):
                        raise ValueError(
                            "Insufficient class-matched rows in partition robustness audit."
                        )
                    removed_rows.extend(candidates[:needed].astype(int).tolist())
                train_index = np.concatenate(
                    [
                        np.setdiff1d(
                            heldout_train, np.asarray(removed_rows, dtype=int)
                        ),
                        sibling_rows,
                    ]
                )
                protocol = f"sibling_views_exposed_size_matched_{dose}"
                protocol_indices[protocol] = train_index
                protocol_metrics[protocol] = _fit_group_protocol(
                    compact,
                    view_labels,
                    train_index,
                    fixed_test,
                    trees=trees,
                    model_seed=model_seed,
                )
            truth = view_labels[fixed_test]
            for protocol, metrics in protocol_metrics.items():
                train_index = protocol_indices[protocol]
                rows.append(
                    {
                        "partition_seed": partition_seed,
                        "removal_draw": removal_draw,
                        "model_seed": model_seed,
                        "protocol": protocol,
                        "train_rows": int(len(train_index)),
                        "test_rows": int(len(fixed_test)),
                        "test_groups": int(len(test_groups)),
                        "test_c0": int((truth == 0).sum()),
                        "test_c1": int((truth == 1).sum()),
                        "test_c2": int((truth == 2).sum()),
                        "test_c3": int((truth == 3).sum()),
                        "train_c0": int((view_labels[train_index] == 0).sum()),
                        "train_c1": int((view_labels[train_index] == 1).sum()),
                        "train_c2": int((view_labels[train_index] == 2).sum()),
                        "train_c3": int((view_labels[train_index] == 3).sum()),
                        "partition_stratified_by_class": True,
                        "evaluation_view_index": 0,
                        "model_fit_reused_across_removal_draws": protocol
                        in fixed_metrics,
                        "randomness_varied": "partition_and_class_matched_removal",
                        **metrics,
                    }
                )
    audit_rows = pd.DataFrame(rows)
    difference_rows: list[dict[str, object]] = []
    for (partition_seed, removal_draw), group in audit_rows.groupby(
        ["partition_seed", "removal_draw"], sort=True
    ):
        baseline = group[group["protocol"] == "held_out_groups"].iloc[0]
        for _, treatment in group[
            group["protocol"] != "held_out_groups"
        ].iterrows():
            row: dict[str, object] = {
                "partition_seed": int(partition_seed),
                "removal_draw": int(removal_draw),
                "comparison": f"{treatment['protocol']}_minus_held_out_groups",
                "exposed_protocol": treatment["protocol"],
                "train_row_difference": int(
                    treatment["train_rows"] - baseline["train_rows"]
                ),
            }
            for metric in (
                "balanced_accuracy",
                "recall_c0",
                "recall_c1",
                "recall_c2",
                "recall_c3",
            ):
                row[f"{metric}_paired_difference"] = float(
                    treatment[metric] - baseline[metric]
                )
            difference_rows.append(row)
    differences = pd.DataFrame(difference_rows)
    partition_values = (
        differences.groupby(["exposed_protocol", "partition_seed"], as_index=False)
        .agg(
            balanced_accuracy_paired_difference=(
                "balanced_accuracy_paired_difference",
                "mean",
            ),
            recall_c0_paired_difference=("recall_c0_paired_difference", "mean"),
            recall_c1_paired_difference=("recall_c1_paired_difference", "mean"),
            recall_c2_paired_difference=("recall_c2_paired_difference", "mean"),
            recall_c3_paired_difference=("recall_c3_paired_difference", "mean"),
        )
    )
    summary_rows: list[dict[str, object]] = []
    for protocol, group in partition_values.groupby("exposed_protocol", sort=True):
        values = group["balanced_accuracy_paired_difference"].to_numpy(float)
        summary_rows.append(
            {
                "exposed_protocol": protocol,
                "partitions": int(len(group)),
                "removal_draws_per_partition": removal_draws,
                "balanced_accuracy_difference_median": float(np.median(values)),
                "balanced_accuracy_difference_min": float(np.min(values)),
                "balanced_accuracy_difference_max": float(np.max(values)),
                "balanced_accuracy_difference_q025": float(np.quantile(values, 0.025)),
                "balanced_accuracy_difference_q975": float(np.quantile(values, 0.975)),
                "partitions_with_positive_difference_fraction": float(
                    np.mean(values > 0)
                ),
                **{
                    f"{metric}_difference_median": float(
                        group[f"{metric}_paired_difference"].median()
                    )
                    for metric in ("recall_c0", "recall_c1", "recall_c2", "recall_c3")
                },
                "uncertainty_unit": "class_stratified_label_group_partition",
            }
        )
    return audit_rows, differences, pd.DataFrame(summary_rows)


def _parse_utc_naive(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True).dt.tz_convert(None)


def _load_rms_average(directory: Path) -> pd.DataFrame:
    frames = [pd.read_csv(path, index_col=0, parse_dates=True) for path in sorted(directory.glob("rms_DAS.BRNZ..*E.csv"))]
    if not frames:
        raise FileNotFoundError(f"No Brienz RMS files found under {directory}")
    reference = frames[0]
    values = np.nanmean(np.stack([frame.to_numpy(float) for frame in frames]), axis=0)
    return pd.DataFrame(values, index=reference.index, columns=reference.columns).sort_index()


def _nearest_values(series: pd.Series, times: pd.Series) -> np.ndarray:
    index = pd.DatetimeIndex(series.index)
    positions = index.get_indexer(pd.DatetimeIndex(times), method="nearest")
    if (positions < 0).any():
        raise ValueError("A radar event lies outside the Brienz RMS support.")
    return series.iloc[positions].to_numpy(float)


def _add_detection_durations(
    detections: pd.DataFrame,
    stride_seconds: float,
    *,
    classification_window_seconds: float,
) -> pd.DataFrame:
    output = detections.copy()
    if output.empty:
        for column in (
            "support_start_time",
            "decision_time",
            "last_qualifying_output_time",
            "duration_seconds",
            "duration_hours",
            "classification_window_seconds",
            "output_stride_seconds",
        ):
            output[column] = []
        return output
    output["support_start_time"] = pd.to_datetime(output["start"])
    output["decision_time"] = output["support_start_time"] + pd.Timedelta(
        seconds=classification_window_seconds
    )
    output["last_qualifying_output_time"] = pd.to_datetime(output["end"])
    output["end"] = output["last_qualifying_output_time"] + pd.Timedelta(
        seconds=classification_window_seconds
    )
    output["duration_seconds"] = (
        pd.to_datetime(output["end"]) - pd.to_datetime(output["start"])
    ).dt.total_seconds()
    output["duration_hours"] = output["duration_seconds"] / 3600.0
    output["classification_window_seconds"] = float(classification_window_seconds)
    output["output_stride_seconds"] = float(stride_seconds)
    return output


def _overall_event_metrics(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    monitored_hours: float,
) -> dict[str, float | int]:
    radar_events = int(len(events))
    detection_episodes = int(len(detections))
    matched_events = int(events["matched"].sum()) if radar_events else 0
    matched_detections = int(detections["matched"].sum()) if detection_episodes else 0
    missed = radar_events - matched_events
    unmatched = detection_episodes - matched_detections
    catalog_match_fraction = matched_events / radar_events if radar_events else np.nan
    episode_confirmation_fraction = matched_detections / detection_episodes if detection_episodes else np.nan
    durations = detections.get("duration_seconds", pd.Series(dtype=float)).to_numpy(float)
    unmatched_durations = detections.loc[
        ~detections["matched"].astype(bool), "duration_seconds"
    ].to_numpy(float) if detection_episodes else np.array([], dtype=float)
    support_offset = (
        events.loc[events["matched"], "support_start_offset_seconds"].dropna().to_numpy(float)
        if "support_start_offset_seconds" in events.columns
        else np.array([], dtype=float)
    )
    completion_offset = (
        events.loc[
            events["matched"], "first_window_completion_offset_seconds"
        ].dropna().to_numpy(float)
        if "first_window_completion_offset_seconds" in events.columns
        else np.array([], dtype=float)
    )
    return {
        "radar_events": radar_events,
        "matched_radar_events": matched_events,
        "missed_radar_events": missed,
        "detection_episodes": detection_episodes,
        "matched_detection_episodes": matched_detections,
        "unmatched_detection_episodes": unmatched,
        "observed_radar_event_match_fraction": catalog_match_fraction,
        "das_episode_radar_confirmation_fraction": episode_confirmation_fraction,
        "monitored_hours": monitored_hours,
        "unmatched_detections_per_monitored_hour": unmatched / monitored_hours
        if monitored_hours
        else np.nan,
        "detection_state_hours": float(np.nansum(durations) / 3600.0),
        "unmatched_detection_state_hours_per_monitored_hour": float(
            np.nansum(unmatched_durations) / 3600.0 / monitored_hours
        )
        if monitored_hours
        else np.nan,
        "episode_duration_median_seconds": float(np.nanmedian(durations))
        if len(durations)
        else np.nan,
        "episode_duration_q90_seconds": float(np.nanquantile(durations, 0.9))
        if len(durations)
        else np.nan,
        "support_start_offset_median_seconds": float(np.median(support_offset))
        if len(support_offset)
        else np.nan,
        "support_start_offset_q25_seconds": float(np.quantile(support_offset, 0.25))
        if len(support_offset)
        else np.nan,
        "support_start_offset_q75_seconds": float(np.quantile(support_offset, 0.75))
        if len(support_offset)
        else np.nan,
        "first_window_completion_offset_median_seconds": float(np.median(completion_offset))
        if len(completion_offset)
        else np.nan,
        "first_window_completion_offset_q25_seconds": float(np.quantile(completion_offset, 0.25))
        if len(completion_offset)
        else np.nan,
        "first_window_completion_offset_q75_seconds": float(np.quantile(completion_offset, 0.75))
        if len(completion_offset)
        else np.nan,
        "radar_events_with_multiple_eligible_episodes": int(
            (pd.to_numeric(events["eligible_detection_count"], errors="coerce") > 1).sum()
        )
        if "eligible_detection_count" in events
        else np.nan,
        "das_episodes_with_multiple_eligible_events": int(
            (pd.to_numeric(detections["eligible_event_count"], errors="coerce") > 1).sum()
        )
        if "eligible_event_count" in detections
        else np.nan,
    }


def _event_table(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    monitored_hours: float,
    config: dict[str, Any],
) -> pd.DataFrame:
    brienz = config["brienz"]
    rows: list[dict[str, object]] = []

    def add_row(stratum_type: str, stratum: str, selected: pd.DataFrame) -> None:
        support_offset = selected.loc[
            selected["matched"], "support_start_offset_seconds"
        ].dropna().to_numpy(float)
        completion_offset = selected.loc[
            selected["matched"], "first_window_completion_offset_seconds"
        ].dropna().to_numpy(float)
        overall_metrics = _overall_event_metrics(events, detections, monitored_hours)
        rows.append(
            {
                "protocol": "published_date_split_event_replay",
                "stratum_type": stratum_type,
                "stratum": stratum,
                "radar_events": int(len(selected)),
                "matched_radar_events": int(selected["matched"].sum()),
                "missed_radar_events": int(len(selected) - selected["matched"].sum()),
                "observed_radar_event_match_fraction": float(selected["matched"].mean()) if len(selected) else np.nan,
                "support_start_offset_median_seconds": float(np.median(support_offset))
                if len(support_offset)
                else np.nan,
                "support_start_offset_q25_seconds": float(np.quantile(support_offset, 0.25))
                if len(support_offset)
                else np.nan,
                "support_start_offset_q75_seconds": float(np.quantile(support_offset, 0.75))
                if len(support_offset)
                else np.nan,
                "first_window_completion_offset_median_seconds": float(np.median(completion_offset))
                if len(completion_offset)
                else np.nan,
                "first_window_completion_offset_q25_seconds": float(np.quantile(completion_offset, 0.25))
                if len(completion_offset)
                else np.nan,
                "first_window_completion_offset_q75_seconds": float(np.quantile(completion_offset, 0.75))
                if len(completion_offset)
                else np.nan,
                "detection_episodes": int(len(detections)) if stratum_type == "overall" else np.nan,
                "matched_detection_episodes": int(detections["matched"].sum()) if stratum_type == "overall" else np.nan,
                "unmatched_detection_episodes": int((~detections["matched"]).sum()) if stratum_type == "overall" else np.nan,
                "das_episode_radar_confirmation_fraction": overall_metrics["das_episode_radar_confirmation_fraction"]
                if stratum_type == "overall"
                else np.nan,
                "monitored_hours": monitored_hours if stratum_type == "overall" else np.nan,
                "unmatched_detections_per_monitored_hour": (
                    float((~detections["matched"]).sum() / monitored_hours)
                    if stratum_type == "overall" and monitored_hours
                    else np.nan
                ),
                "detection_state_hours": overall_metrics["detection_state_hours"]
                if stratum_type == "overall"
                else np.nan,
                "unmatched_detection_state_hours_per_monitored_hour": overall_metrics[
                    "unmatched_detection_state_hours_per_monitored_hour"
                ]
                if stratum_type == "overall"
                else np.nan,
                "episode_duration_median_seconds": overall_metrics["episode_duration_median_seconds"]
                if stratum_type == "overall"
                else np.nan,
                "episode_duration_q90_seconds": overall_metrics["episode_duration_q90_seconds"]
                if stratum_type == "overall"
                else np.nan,
                "radar_events_with_multiple_eligible_episodes": overall_metrics[
                    "radar_events_with_multiple_eligible_episodes"
                ]
                if stratum_type == "overall"
                else np.nan,
                "das_episodes_with_multiple_eligible_events": overall_metrics[
                    "das_episodes_with_multiple_eligible_events"
                ]
                if stratum_type == "overall"
                else np.nan,
                "probability_threshold": float(brienz["probability_threshold"]),
                "merge_gap_seconds": float(brienz["detection_merge_gap_seconds"]),
                "match_tolerance_seconds": float(brienz["event_match_tolerance_seconds"]),
                "june15_policy": "strict_no_adjustment",
                "estimand_label": "observed_radar_catalog_match_fraction_on_future_date_record",
            }
        )

    add_row("overall", "all", events)
    for name in brienz["size_strata_names"]:
        add_row("radar_size", str(name), events[events["size_stratum"] == name])
    for name in brienz["noise_strata_names"]:
        add_row("pre_event_noise", str(name), events[events["noise_stratum"] == name])
    return pd.DataFrame(rows)


def _calendar_day_bootstrap(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    prediction_times: pd.DatetimeIndex,
    *,
    stride_seconds: float,
    draws: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.date_range(prediction_times.min().floor("D"), prediction_times.max().floor("D"), freq="D")
    daily_rows: list[dict[str, object]] = []
    support_offset_by_day: dict[pd.Timestamp, np.ndarray] = {}
    completion_offset_by_day: dict[pd.Timestamp, np.ndarray] = {}
    for day in days:
        next_day = day + pd.Timedelta(days=1)
        event_part = events[(events["start"] >= day) & (events["start"] < next_day)]
        detection_part = detections[(detections["start"] >= day) & (detections["start"] < next_day)]
        monitored_steps = int(((prediction_times >= day) & (prediction_times < next_day)).sum())
        support_offset_by_day[day] = event_part.loc[
            event_part["matched"], "support_start_offset_seconds"
        ].dropna().to_numpy(float)
        completion_offset_by_day[day] = event_part.loc[
            event_part["matched"], "first_window_completion_offset_seconds"
        ].dropna().to_numpy(float)
        daily_rows.append(
            {
                "calendar_day": day,
                "radar_events": int(len(event_part)),
                "matched_radar_events": int(event_part["matched"].sum()),
                "observed_radar_event_match_fraction": float(event_part["matched"].mean())
                if len(event_part)
                else np.nan,
                "detection_episodes": int(len(detection_part)),
                "radar_confirmed_detection_episodes": int(
                    detection_part["matched"].sum()
                ),
                "unmatched_detection_episodes": int((~detection_part["matched"]).sum()),
                "das_episode_radar_confirmation_fraction": float(
                    detection_part["matched"].mean()
                )
                if len(detection_part)
                else np.nan,
                "monitored_hours": monitored_steps * stride_seconds / 3600.0,
            }
        )
    daily = pd.DataFrame(daily_rows)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for draw in range(draws):
        selected = rng.integers(0, len(daily), size=len(daily))
        sample = daily.iloc[selected]
        event_total = int(sample["radar_events"].sum())
        matched_total = int(sample["matched_radar_events"].sum())
        monitored_hours = float(sample["monitored_hours"].sum())
        unmatched = int(sample["unmatched_detection_episodes"].sum())
        support_parts = [
            support_offset_by_day[days[index]]
            for index in selected
            if len(support_offset_by_day[days[index]])
        ]
        completion_parts = [
            completion_offset_by_day[days[index]]
            for index in selected
            if len(completion_offset_by_day[days[index]])
        ]
        support_offset = np.concatenate(support_parts) if support_parts else np.array([], dtype=float)
        completion_offset = np.concatenate(completion_parts) if completion_parts else np.array([], dtype=float)
        rows.append(
            {
                "draw": draw,
                "sampled_calendar_days": int(len(daily)),
                "radar_events": event_total,
                "observed_radar_event_match_fraction": matched_total / event_total if event_total else np.nan,
                "unmatched_detections_per_monitored_hour": unmatched / monitored_hours if monitored_hours else np.nan,
                "median_support_start_offset_seconds": float(np.median(support_offset))
                if len(support_offset)
                else np.nan,
                "median_first_window_completion_offset_seconds": float(np.median(completion_offset))
                if len(completion_offset)
                else np.nan,
                "cluster_unit": "calendar_day",
            }
        )
    return pd.DataFrame(rows), daily


def _leave_one_day_out(daily: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    total_events = int(daily["radar_events"].sum())
    total_matched = int(daily["matched_radar_events"].sum())
    total_unmatched = int(daily["unmatched_detection_episodes"].sum())
    total_detections = int(daily["detection_episodes"].sum())
    total_confirmed_detections = int(daily["radar_confirmed_detection_episodes"].sum())
    total_hours = float(daily["monitored_hours"].sum())
    for _, day_row in daily.iterrows():
        events = total_events - int(day_row["radar_events"])
        matched = total_matched - int(day_row["matched_radar_events"])
        unmatched = total_unmatched - int(day_row["unmatched_detection_episodes"])
        detections = total_detections - int(day_row["detection_episodes"])
        confirmed_detections = total_confirmed_detections - int(
            day_row["radar_confirmed_detection_episodes"]
        )
        hours = total_hours - float(day_row["monitored_hours"])
        rows.append(
            {
                "excluded_calendar_day": day_row["calendar_day"],
                "radar_events": events,
                "matched_radar_events": matched,
                "observed_radar_event_match_fraction": matched / events if events else np.nan,
                "unmatched_detection_episodes": unmatched,
                "detection_episodes": detections,
                "radar_confirmed_detection_episodes": confirmed_detections,
                "das_episode_radar_confirmation_fraction": confirmed_detections / detections
                if detections
                else np.nan,
                "unmatched_detections_per_monitored_hour": unmatched / hours if hours else np.nan,
                "excluded_day_event_fraction": int(day_row["radar_events"]) / total_events
                if total_events
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _match_shifted_day(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    *,
    support_start: pd.Timestamp,
    period_seconds: float,
    shift_seconds: float,
    tolerance_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match one day's events to a circularly shifted episode sequence."""

    n_events = len(events)
    n_detections = len(detections)
    matched_events = np.zeros(n_events, dtype=bool)
    matched_detections = np.zeros(n_detections, dtype=bool)
    if not n_events or not n_detections:
        return matched_events, matched_detections
    event_start = (
        pd.to_datetime(events["start"]) - support_start
    ).dt.total_seconds().to_numpy(float)
    event_end = (
        pd.to_datetime(events["end"]) - support_start
    ).dt.total_seconds().to_numpy(float)
    original_start = (
        pd.to_datetime(detections["start"]) - support_start
    ).dt.total_seconds().to_numpy(float)
    duration = (
        pd.to_datetime(detections["end"]) - pd.to_datetime(detections["start"])
    ).dt.total_seconds().to_numpy(float)
    shifted_start = np.mod(original_start + shift_seconds, period_seconds)
    shifted_end = shifted_start + duration
    eligible = np.zeros((n_events, n_detections), dtype=bool)
    pair_cost = np.zeros((n_events, n_detections), dtype=float)
    for event_index in range(n_events):
        for detection_index in range(n_detections):
            segments = [(shifted_start[detection_index], min(shifted_end[detection_index], period_seconds))]
            if shifted_end[detection_index] > period_seconds:
                segments.append((0.0, shifted_end[detection_index] - period_seconds))
            distances: list[float] = []
            for segment_start, segment_end in segments:
                if segment_end < event_start[event_index]:
                    distance = event_start[event_index] - segment_end
                elif segment_start > event_end[event_index]:
                    distance = segment_start - event_end[event_index]
                else:
                    distance = 0.0
                distances.append(float(distance))
            boundary_distance = min(distances)
            if boundary_distance <= tolerance_seconds:
                eligible[event_index, detection_index] = True
                pair_cost[event_index, detection_index] = (
                    boundary_distance * 1_000_000.0
                    + abs(shifted_start[detection_index] - event_start[event_index])
                    + (event_index * (n_detections + 1) + detection_index) * 1e-9
                )
    if not eligible.any():
        return matched_events, matched_detections
    max_pair_cost = float(pair_cost[eligible].max(initial=0.0))
    unmatched_penalty = (max_pair_cost + 1.0) * (min(n_events, n_detections) + 1.0)
    cost = np.full(
        (n_events, n_detections + n_events),
        unmatched_penalty * 2.0,
        dtype=float,
    )
    cost[:, :n_detections][eligible] = pair_cost[eligible]
    for event_index in range(n_events):
        cost[event_index, n_detections + event_index] = unmatched_penalty
    row_index, column_index = linear_sum_assignment(cost)
    for event_index, detection_index in zip(row_index, column_index, strict=True):
        if detection_index < n_detections and eligible[event_index, detection_index]:
            matched_events[event_index] = True
            matched_detections[detection_index] = True
    return matched_events, matched_detections


def _temporal_chance_null(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    prediction_times: pd.DatetimeIndex,
    *,
    stride_seconds: float,
    tolerance_seconds: float,
    draws: int,
    seed: int,
    report_without_june15: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within-day circular shifts preserve episode clustering and monitored support."""

    policies: list[tuple[str, pd.Timestamp | None]] = [("all_test_days", None)]
    if report_without_june15:
        policies.append(("excluding_2023_06_15", pd.Timestamp("2023-06-15")))
    draw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    strata = ["all", "small", "medium", "large"]
    for policy_index, (policy, excluded_day) in enumerate(policies):
        event_rows = events.copy()
        detection_rows = detections.copy()
        support_times = prediction_times
        if excluded_day is not None:
            event_rows = event_rows[
                pd.to_datetime(event_rows["start"]).dt.floor("D") != excluded_day
            ].copy()
            detection_rows = detection_rows[
                pd.to_datetime(detection_rows["start"]).dt.floor("D") != excluded_day
            ].copy()
            support_times = prediction_times[prediction_times.floor("D") != excluded_day]
        event_rows = event_rows.sort_values(["start", "end"]).reset_index(drop=True)
        detection_rows = detection_rows.sort_values(["start", "end"]).reset_index(drop=True)
        observed_events, observed_detections = match_event_intervals_one_to_one(
            event_rows,
            detection_rows,
            tolerance_seconds=tolerance_seconds,
        )
        day_values = sorted(pd.DatetimeIndex(support_times).floor("D").unique())
        day_payload: list[dict[str, object]] = []
        for day in day_values:
            day = pd.Timestamp(day)
            next_day = day + pd.Timedelta(days=1)
            day_times = support_times[(support_times >= day) & (support_times < next_day)]
            if not len(day_times):
                continue
            day_events = event_rows[
                (pd.to_datetime(event_rows["start"]) >= day)
                & (pd.to_datetime(event_rows["start"]) < next_day)
            ].copy()
            day_detections = detection_rows[
                (pd.to_datetime(detection_rows["start"]) >= day)
                & (pd.to_datetime(detection_rows["start"]) < next_day)
            ].copy()
            day_payload.append(
                {
                    "day": day,
                    "events": day_events,
                    "detections": day_detections,
                    "event_indices": day_events.index.to_numpy(int),
                    "detection_indices": day_detections.index.to_numpy(int),
                    "support_start": pd.Timestamp(day_times.min()),
                    "support_steps": int(len(day_times)),
                    "period_seconds": float(len(day_times) * stride_seconds),
                }
            )
        rng = np.random.default_rng(seed + policy_index)
        for draw in range(draws):
            event_matched = np.zeros(len(event_rows), dtype=bool)
            detection_matched = np.zeros(len(detection_rows), dtype=bool)
            for payload in day_payload:
                support_steps = int(payload["support_steps"])
                shift_steps = int(rng.integers(0, support_steps))
                matched_event_day, matched_detection_day = _match_shifted_day(
                    payload["events"],
                    payload["detections"],
                    support_start=payload["support_start"],
                    period_seconds=float(payload["period_seconds"]),
                    shift_seconds=shift_steps * stride_seconds,
                    tolerance_seconds=tolerance_seconds,
                )
                event_matched[payload["event_indices"]] = matched_event_day
                detection_matched[payload["detection_indices"]] = matched_detection_day
            for stratum in strata:
                stratum_mask = (
                    np.ones(len(event_rows), dtype=bool)
                    if stratum == "all"
                    else event_rows["size_stratum"].astype(str).to_numpy() == stratum
                )
                draw_rows.append(
                    {
                        "policy": policy,
                        "draw": draw,
                        "stratum": stratum,
                        "radar_events": int(stratum_mask.sum()),
                        "null_matched_radar_events": int(
                            (event_matched & stratum_mask).sum()
                        ),
                        "null_matched_detection_episodes": int(
                            detection_matched.sum()
                        )
                        if stratum == "all"
                        else np.nan,
                        "null_shift_unit": "common_within_day_circular_episode_sequence",
                    }
                )
        policy_draws = pd.DataFrame(
            [row for row in draw_rows if row["policy"] == policy]
        )
        for stratum in strata:
            stratum_events = observed_events
            if stratum != "all":
                stratum_events = stratum_events[
                    stratum_events["size_stratum"].astype(str) == stratum
                ]
            observed_count = int(stratum_events["matched"].sum())
            values = policy_draws.loc[
                policy_draws["stratum"] == stratum,
                "null_matched_radar_events",
            ].to_numpy(int)
            summary_rows.append(
                {
                    "policy": policy,
                    "stratum": stratum,
                    "draws": draws,
                    "radar_events": int(len(stratum_events)),
                    "detection_episodes": int(len(observed_detections))
                    if stratum == "all"
                    else np.nan,
                    "observed_matched_radar_events": observed_count,
                    "observed_matched_detection_episodes": int(
                        observed_detections["matched"].sum()
                    )
                    if stratum == "all"
                    else np.nan,
                    "null_matched_events_median": float(np.median(values)),
                    "null_matched_events_q025": float(np.quantile(values, 0.025)),
                    "null_matched_events_q975": float(np.quantile(values, 0.975)),
                    "empirical_exceedance_probability": float(
                        (1 + np.sum(values >= observed_count)) / (draws + 1)
                    ),
                    "episode_count_preserved": True,
                    "episode_duration_preserved": True,
                    "within_day_relative_spacing_preserved": True,
                    "radar_intervals_preserved": True,
                    "monitored_support_preserved": True,
                    "matching_rule": "maximum_cardinality_one_to_one_with_60s_tolerance",
                }
            )
    return pd.DataFrame(draw_rows), pd.DataFrame(summary_rows)


def _information_flow_table(
    compact: np.ndarray,
    labels_csv: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    audit = config["brienz"]["split_audit"]
    return pd.DataFrame(
        [
            {
                "stage": "raw_DAS_record",
                "unit": "25.6_s_signal_window",
                "dimensions": "6000_time_samples_by_512_channels_in_source_files",
                "used_directly_in_this_audit": False,
                "split_applied_here": False,
                "exposure_status": "not_reconstructed",
            },
            {
                "stage": "released_augmented_feature_table",
                "unit": "label_group_view",
                "dimensions": f"{len(labels_csv)}_groups_by_{int(audit['views_per_label'])}_views_by_14336_features",
                "used_directly_in_this_audit": True,
                "split_applied_here": False,
                "exposure_status": "upstream_feature_construction_and_global_exposure_unresolved",
            },
            {
                "stage": "compact_downstream_representation",
                "unit": "label_group_view",
                "dimensions": f"14_frequency_rows_by_16_channel_blocks_by_mean_and_RMS_equals_{compact.shape[1]}",
                "used_directly_in_this_audit": True,
                "split_applied_here": False,
                "exposure_status": "deterministic_pooling_without_labels",
            },
            {
                "stage": "group_partition",
                "unit": "manual_label_group_with_all_15_views",
                "dimensions": "class_stratified_75_25_partition",
                "used_directly_in_this_audit": True,
                "split_applied_here": True,
                "exposure_status": "held_out_group_siblings_controlled_by_protocol",
            },
            {
                "stage": "evaluation_row",
                "unit": "first_released_view_per_held_out_group",
                "dimensions": "one_448_feature_row_per_test_group",
                "used_directly_in_this_audit": True,
                "split_applied_here": False,
                "exposure_status": "view_0_is_first_released_view_not_verified_unaugmented",
            },
            {
                "stage": "ExtraTrees_classifier",
                "unit": "released_downstream_representation_row",
                "dimensions": f"{int(audit['trees'])}_trees_four_classes",
                "used_directly_in_this_audit": True,
                "split_applied_here": False,
                "exposure_status": "claim_limited_to_sibling_exposure_within_released_table",
            },
        ]
    )


def _apply_june15_policy(
    events: pd.DataFrame,
    detections: pd.DataFrame,
    policy: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    event_rows = events.copy()
    detection_rows = detections.copy()
    if policy != "day_level_15_june_sensitivity":
        return event_rows, detection_rows
    june15 = pd.Timestamp("2023-06-15").date()
    event_day = pd.to_datetime(event_rows["start"]).dt.date == june15
    detection_day = pd.to_datetime(detection_rows["start"]).dt.date == june15
    if detection_day.any():
        event_rows.loc[event_day, "matched"] = True
    if event_day.any():
        detection_rows.loc[detection_day, "matched"] = True
    return event_rows, detection_rows


def _brienz_event_sensitivity(
    test_times: pd.DatetimeIndex,
    test_class: np.ndarray,
    test_probability: np.ndarray,
    radar: pd.DataFrame,
    monitored_hours: float,
    stride_seconds: float,
    config: dict[str, Any],
) -> pd.DataFrame:
    brienz = config["brienz"]
    spec = brienz["event_sensitivity"]
    c2 = int(brienz["slope_failure_class"])
    rows: list[dict[str, object]] = []
    for threshold in spec["probability_thresholds"]:
        threshold_value = float(threshold)
        detection_window_mask = (test_class == c2) & (test_probability[:, c2] >= threshold_value)
        for merge_gap in spec["detection_merge_gap_seconds"]:
            detections = _add_detection_durations(
                merge_detection_times(
                    test_times[detection_window_mask],
                    merge_gap_seconds=float(merge_gap),
                ),
                stride_seconds,
                classification_window_seconds=float(
                    brienz["classification_window_seconds"]
                ),
            )
            for tolerance in spec["event_match_tolerance_seconds"]:
                for mode in spec["matching_modes"]:
                    if mode == "one_to_one":
                        matched_events, matched_detections = match_event_intervals_one_to_one(
                            radar,
                            detections,
                            tolerance_seconds=float(tolerance),
                        )
                    elif mode == "many_to_one":
                        matched_events, matched_detections = match_event_intervals(
                            radar,
                            detections,
                            tolerance_seconds=float(tolerance),
                        )
                    else:
                        raise ValueError(f"Unknown Brienz matching mode: {mode}")
                    for policy in spec["june15_policies"]:
                        policy_events, policy_detections = _apply_june15_policy(
                            matched_events,
                            matched_detections,
                            str(policy),
                        )
                        metrics = _overall_event_metrics(
                            policy_events,
                            policy_detections,
                            monitored_hours,
                        )
                        rows.append(
                            {
                                "probability_threshold": threshold_value,
                                "merge_gap_seconds": float(merge_gap),
                                "match_tolerance_seconds": float(tolerance),
                                "matching_mode": mode,
                                "june15_policy": policy,
                                **metrics,
                            }
                        )
    return pd.DataFrame(rows)


def _published_protocol_ladder(
    all_times: pd.DatetimeIndex,
    class_prediction: np.ndarray,
    probabilities: np.ndarray,
    radar_all: pd.DataFrame,
    test_times: pd.DatetimeIndex,
    test_class: np.ndarray,
    test_probability: np.ndarray,
    primary_events: pd.DataFrame,
    primary_detections: pd.DataFrame,
    stride_seconds: float,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Reproduce the public notebook before applying each audit intervention."""

    brienz = config["brienz"]
    c2 = int(brienz["slope_failure_class"])
    full_radar = radar_all[
        (radar_all["start"] >= all_times.min())
        & (radar_all["start"] <= all_times.max())
        & (pd.to_numeric(radar_all["size_category"], errors="coerce") > 0)
    ].copy()
    published_windows = pd.DataFrame(
        {
            "start": all_times[(class_prediction == c2) & (probabilities[:, c2] > 0.70)],
        }
    )
    published_windows["end"] = published_windows["start"]
    many_events, many_windows = match_event_intervals(
        full_radar, published_windows, tolerance_seconds=60.0
    )
    june15 = pd.Timestamp("2023-06-15").date()
    adjusted_events = many_events["matched"].copy()
    adjusted_windows = many_windows["matched"].copy()
    adjusted_events |= pd.to_datetime(many_events["start"]).dt.date == june15
    adjusted_windows |= pd.to_datetime(many_windows["start"]).dt.date == june15

    future_mask_070 = (test_class == c2) & (test_probability[:, c2] > 0.70)
    future_windows = pd.DataFrame({"start": test_times[future_mask_070]})
    future_windows["end"] = future_windows["start"]
    future_events_many, future_windows_many = match_event_intervals(
        radar_all[
            (radar_all["start"] >= test_times.min())
            & (radar_all["start"] <= test_times.max())
            & (pd.to_numeric(radar_all["size_category"], errors="coerce") > 0)
        ],
        future_windows,
        tolerance_seconds=60.0,
    )
    episodes_070 = _add_detection_durations(
        merge_detection_times(test_times[future_mask_070], merge_gap_seconds=60.0),
        stride_seconds,
        classification_window_seconds=float(brienz["classification_window_seconds"]),
    )
    episode_events_070, episode_detections_070 = match_event_intervals_one_to_one(
        future_events_many.drop(columns=["matched", "matched_detection_ids"], errors="ignore"),
        episodes_070,
        tolerance_seconds=60.0,
    )

    rows = [
        {
            "step": "published_article_report",
            "threshold": 0.70,
            "time_period": "full published monitoring period",
            "das_unit": "classification windows",
            "radar_events": 727,
            "das_detections": 993,
            "matched_radar_events": 295,
            "matched_das_detections": 950,
            "radar_catalog_match_fraction": 295 / 727,
            "das_radar_confirmation_fraction": 950 / 993,
            "automatic_radar_or_day_rule_hits": 896,
            "manual_das_confirmations_added": 54,
            "manual_adjudication_records_released": False,
            "june15_handling": "all June 15 detections/events treated as matched",
            "reconciliation_note": "950 = 896 automatic radar/day-rule hits + 54 manually confirmed DAS windows",
            "source": "Kang et al. article",
        },
        {
            "step": "released_notebook_automatic_stage_rerun",
            "threshold": 0.70,
            "time_period": f"{all_times.min()} to {all_times.max()}",
            "das_unit": "classification windows",
            "radar_events": int(len(many_events)),
            "das_detections": int(len(many_windows)),
            "matched_radar_events": int(adjusted_events.sum()),
            "matched_das_detections": int(adjusted_windows.sum()),
            "radar_catalog_match_fraction": float(adjusted_events.mean()),
            "das_radar_confirmation_fraction": float(adjusted_windows.mean()),
            "automatic_radar_or_day_rule_hits": int(adjusted_windows.sum()),
            "manual_das_confirmations_added": np.nan,
            "manual_adjudication_records_released": False,
            "june15_handling": "public notebook day-level adjustment",
            "reconciliation_note": "Reruns the automatic stage only; the 54 manual confirmations are not individually released",
            "source": "released main.ipynb rerun from archived arrays",
        },
        {
            "step": "future_date_restriction",
            "threshold": 0.70,
            "time_period": "June 15 onward",
            "das_unit": "classification windows",
            "radar_events": int(len(future_events_many)),
            "das_detections": int(len(future_windows_many)),
            "matched_radar_events": int(future_events_many["matched"].sum()),
            "matched_das_detections": int(future_windows_many["matched"].sum()),
            "radar_catalog_match_fraction": float(future_events_many["matched"].mean()),
            "das_radar_confirmation_fraction": float(future_windows_many["matched"].mean()),
            "automatic_radar_or_day_rule_hits": np.nan,
            "manual_das_confirmations_added": np.nan,
            "manual_adjudication_records_released": False,
            "june15_handling": "no adjustment",
            "reconciliation_note": "Audit intervention; not the published estimand",
            "source": "audit intervention",
        },
        {
            "step": "episode_merging_and_optimal_assignment",
            "threshold": 0.70,
            "time_period": "June 15 onward",
            "das_unit": "episodes merged at start gaps <60 s",
            "radar_events": int(len(episode_events_070)),
            "das_detections": int(len(episode_detections_070)),
            "matched_radar_events": int(episode_events_070["matched"].sum()),
            "matched_das_detections": int(episode_detections_070["matched"].sum()),
            "radar_catalog_match_fraction": float(episode_events_070["matched"].mean()),
            "das_radar_confirmation_fraction": float(episode_detections_070["matched"].mean()),
            "automatic_radar_or_day_rule_hits": np.nan,
            "manual_das_confirmations_added": np.nan,
            "manual_adjudication_records_released": False,
            "june15_handling": "no adjustment",
            "reconciliation_note": "Audit intervention; not the published estimand",
            "source": "audit intervention",
        },
        {
            "step": "strict_primary_audit",
            "threshold": float(brienz["probability_threshold"]),
            "time_period": "June 15 onward",
            "das_unit": "episodes merged at start gaps <60 s",
            "radar_events": int(len(primary_events)),
            "das_detections": int(len(primary_detections)),
            "matched_radar_events": int(primary_events["matched"].sum()),
            "matched_das_detections": int(primary_detections["matched"].sum()),
            "radar_catalog_match_fraction": float(primary_events["matched"].mean()),
            "das_radar_confirmation_fraction": float(primary_detections["matched"].mean()),
            "automatic_radar_or_day_rule_hits": np.nan,
            "manual_das_confirmations_added": np.nan,
            "manual_adjudication_records_released": False,
            "june15_handling": "no adjustment",
            "reconciliation_note": "Primary audit estimand",
            "source": "audit intervention",
        },
    ]
    return pd.DataFrame(rows)


def _plot_replication(
    times: pd.DatetimeIndex,
    probabilities: np.ndarray,
    detections: pd.DataFrame,
    events: pd.DataFrame,
    partition_differences: pd.DataFrame,
    event_table: pd.DataFrame,
    temporal_null_summary: pd.DataFrame,
    output: Path,
) -> None:
    fig = plt.figure(figsize=(13, 9.6), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=[0.17, 1.25, 1.0])
    legend_axis = fig.add_subplot(grid[0, :])
    legend_axis.axis("off")
    timeline_axis = fig.add_subplot(grid[1, :])
    split_axis = fig.add_subplot(grid[2, 0])
    strata_axis = fig.add_subplot(grid[2, 1])

    timeline = pd.Series(probabilities[:, 2], index=times).resample("5min").max()
    timeline_axis.plot(
        timeline.index,
        timeline.values,
        color="#808080",
        alpha=0.48,
        lw=0.6,
        label="5 min maximum P(C2)",
    )
    for detection_index, (_, detection) in enumerate(detections.iterrows()):
        timeline_axis.axvspan(
            detection["start"],
            detection["end"],
            facecolor="#E69F00",
            alpha=0.18,
            edgecolor="none",
            label="Merged DAS episode" if detection_index == 0 else None,
        )
    for matched, color, label in [
        (True, "#0072B2", "Matched radar start"),
        (False, "#C1121F", "Unmatched radar start"),
    ]:
        group = events[events["matched"] == matched]
        timeline_axis.scatter(
            group["start"],
            np.full(len(group), 1.035),
            marker="|",
            s=55,
            color=color,
            linewidths=0.9,
            clip_on=False,
            label=label,
        )
    timeline_axis.axhline(0.75, color="#C1121F", ls="--", lw=1.0, label="Primary audit threshold 0.75")
    timeline_axis.set_ylim(-0.02, 1.08)
    timeline_axis.set_ylabel("Slope-failure probability")
    timeline_axis.set_title("a  Future-date C2 episodes and radar starts", loc="left", fontweight="bold")
    null_row = temporal_null_summary.loc[
        (temporal_null_summary["policy"] == "all_test_days")
        & (temporal_null_summary["stratum"] == "all")
    ].iloc[0]
    timeline_axis.text(
        0.995,
        0.04,
        (
            f"Observed matches: {int(null_row['observed_matched_radar_events'])}; "
            f"shift-null median: {int(null_row['null_matched_events_median'])} "
            f"(95% {int(null_row['null_matched_events_q025'])}-"
            f"{int(null_row['null_matched_events_q975'])})"
        ),
        transform=timeline_axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "#B0B0B0", "alpha": 0.9, "pad": 3},
    )
    handles, legend_labels = timeline_axis.get_legend_handles_labels()
    legend_axis.legend(
        handles,
        legend_labels,
        loc="center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    timeline_axis.xaxis.set_major_formatter(mdates.DateFormatter("%d Jun"))
    timeline_axis.grid(alpha=0.2, axis="y")

    comparisons = [
        "sibling_views_exposed_full_minus_held_out_groups",
        "sibling_views_exposed_size_matched_1_minus_held_out_groups",
        "sibling_views_exposed_size_matched_5_minus_held_out_groups",
        "sibling_views_exposed_size_matched_14_minus_held_out_groups",
    ]
    labels = ["Full", "1 sibling", "5 siblings", "14 siblings"]
    colors = ["#C1121F", "#0072B2", "#009E73", "#E69F00"]
    rng = np.random.default_rng(20260714)
    for index, (comparison, label, color) in enumerate(zip(comparisons, labels, colors, strict=True)):
        values = (
            partition_differences.loc[
                partition_differences["comparison"] == comparison,
                ["partition_seed", "balanced_accuracy_paired_difference"],
            ]
            .groupby("partition_seed", as_index=False)["balanced_accuracy_paired_difference"]
            .mean()["balanced_accuracy_paired_difference"]
            .to_numpy(float)
        )
        jitter = rng.uniform(-0.08, 0.08, size=len(values))
        split_axis.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=30,
            facecolor="white",
            edgecolor=color,
            linewidth=1.1,
            zorder=3,
        )
        split_axis.plot([index - 0.18, index + 0.18], [values.mean(), values.mean()], color=color, lw=2.4)
        split_axis.text(
            index,
            values.max() + 0.003,
            f"med={np.median(values):.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    split_axis.axhline(0, color="#444444", lw=0.8)
    split_axis.set_xticks(range(4), labels)
    split_axis.set_ylabel(r"$\Delta$ balanced accuracy")
    plotted = partition_differences.loc[
        partition_differences["comparison"].isin(comparisons),
        "balanced_accuracy_paired_difference",
    ].to_numpy(float)
    split_axis.set_ylim(min(-0.02, float(plotted.min()) - 0.008), float(plotted.max()) + 0.015)
    split_axis.set_title("b  Grouped-partition sensitivity", loc="left", fontweight="bold")
    split_axis.grid(alpha=0.2, axis="y")

    strata = event_table[event_table["stratum_type"] != "overall"].copy()
    labels = [
        f"{'Size' if kind == 'radar_size' else 'Noise'}\n{name}"
        for kind, name in zip(strata["stratum_type"], strata["stratum"], strict=True)
    ]
    strata_axis.bar(
        range(len(strata)),
        strata["observed_radar_event_match_fraction"],
        color=["#56B4E9"] * 3 + ["#009E73"] * 3,
    )
    for index, row in strata.reset_index(drop=True).iterrows():
        strata_axis.text(
            index,
            row["observed_radar_event_match_fraction"] + 0.025,
            f"n={int(row['radar_events'])}",
            ha="center",
            fontsize=8,
        )
    strata_axis.set_xticks(range(len(labels)), labels)
    strata_axis.set_ylim(0, 1.08)
    strata_axis.set_ylabel("Radar-catalog match fraction")
    strata_axis.set_title("c  Size and noise strata", loc="left", fontweight="bold")
    strata_axis.grid(alpha=0.2, axis="y")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=500)
    plt.close(fig)


@app.command()
def main(
    config_path: Path = typer.Option(
        Path("configs/engineering_geology_revision.yaml"), "--config"
    ),
    figure_only: bool = typer.Option(
        False,
        "--figure-only",
        help="Regenerate Figure 5 from the frozen structured outputs.",
    ),
) -> None:
    config = _read_config(config_path)
    brienz = config["brienz"]
    output_root = _project_path(config["revision"]["output_root"])
    processed_root = _project_path(config["revision"]["processed_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)

    if figure_only:
        class_prediction = np.load(
            _project_path(brienz["class_path"]), allow_pickle=False
        )
        probabilities = np.load(
            _project_path(brienz["probability_path"]), allow_pickle=False
        )
        all_times = _prediction_times(len(class_prediction))
        test_mask = (all_times >= pd.Timestamp(brienz["test_start"])) & (
            all_times < pd.Timestamp(brienz["test_end_exclusive"])
        )
        detections = pd.read_csv(
            output_root / "brienz_detection_episodes.csv",
            parse_dates=["start", "end"],
        )
        events = pd.read_csv(
            output_root / "brienz_radar_event_matches.csv",
            parse_dates=["start", "end"],
        )
        partition_differences = pd.read_csv(
            output_root / "brienz_partition_robustness_differences.csv"
        )
        event_table = pd.read_csv(output_root / "table_4_brienz_event_results.csv")
        temporal_null_summary = pd.read_csv(
            output_root / "brienz_temporal_null_summary.csv"
        )
        _plot_replication(
            all_times[test_mask],
            probabilities[test_mask],
            detections,
            events,
            partition_differences,
            event_table,
            temporal_null_summary,
            output_root / "figure_5_brienz_event_replication.png",
        )
        print(output_root / "figure_5_brienz_event_replication.png")
        return

    labels_csv = pd.read_csv(_project_path(brienz["labels_csv"]), parse_dates=["time"])
    labels_csv = labels_csv.sort_values("index").reset_index(drop=True)
    compact, view_labels, group_id = _compact_features(
        _project_path(brienz["labelled_features_npz"]),
        processed_root / "brienz_compact_augmented_features.npz",
        n_groups=len(labels_csv),
        views_per_label=int(brienz["split_audit"]["views_per_label"]),
        frequency_rows=int(brienz["split_audit"]["compact_frequency_rows"]),
        channel_blocks=int(brienz["split_audit"]["compact_channel_blocks"]),
    )
    expected_labels = np.repeat(
        labels_csv["label"].to_numpy(int), int(brienz["split_audit"]["views_per_label"])
    )
    if not np.array_equal(view_labels, expected_labels):
        raise ValueError("Brienz feature labels are not aligned with labels.csv groups.")
    split_metrics, split_predictions = _run_split_audit(
        compact, view_labels, group_id, labels_csv, config
    )
    paired_split = _paired_augmentation_audit(
        compact, view_labels, group_id, labels_csv, config
    )
    paired_differences = _paired_augmentation_differences(paired_split)
    partition_audit, partition_differences, partition_summary = (
        _partition_robustness_audit(
            compact, view_labels, group_id, labels_csv, config
        )
    )
    information_flow = _information_flow_table(compact, labels_csv, config)

    class_prediction = np.load(_project_path(brienz["class_path"]), allow_pickle=False)
    probabilities = np.load(_project_path(brienz["probability_path"]), allow_pickle=False)
    if len(class_prediction) != len(probabilities):
        raise ValueError("Brienz published class and probability arrays differ in length.")
    all_times = _prediction_times(len(class_prediction))
    test_start = pd.Timestamp(brienz["test_start"])
    configured_end = pd.Timestamp(brienz["test_end_exclusive"])
    test_mask = (all_times >= test_start) & (all_times < configured_end)
    test_times = all_times[test_mask]
    test_class = class_prediction[test_mask]
    test_probability = probabilities[test_mask]
    if len(test_times) == 0 or test_times.min() < test_start:
        raise ValueError("Brienz event replay does not begin on the published future-date test.")
    stride_seconds = float((all_times[1] - all_times[0]).total_seconds())
    if not np.isclose(stride_seconds, float(brienz["released_output_stride_seconds"])):
        raise ValueError("Brienz released output stride differs from the frozen protocol.")
    monitored_hours = len(test_times) * stride_seconds / 3600.0
    c2 = int(brienz["slope_failure_class"])
    detection_window_mask = (test_class == c2) & (
        test_probability[:, c2] >= float(brienz["probability_threshold"])
    )
    detections = _add_detection_durations(
        merge_detection_times(
            test_times[detection_window_mask],
            merge_gap_seconds=float(brienz["detection_merge_gap_seconds"]),
        ),
        stride_seconds,
        classification_window_seconds=float(brienz["classification_window_seconds"]),
    )

    radar_all = pd.read_csv(_project_path(brienz["radar_csv"]))
    radar_all["start"] = _parse_utc_naive(radar_all["start_time"])
    radar_all["end"] = _parse_utc_naive(radar_all["end_time"])
    radar = radar_all[
        (radar_all["start"] >= test_times.min())
        & (radar_all["start"] <= test_times.max())
        & (pd.to_numeric(radar_all["size_category"], errors="coerce") > 0)
    ].copy()
    matched_events, matched_detections = match_event_intervals_one_to_one(
        radar,
        detections,
        tolerance_seconds=float(brienz["event_match_tolerance_seconds"]),
    )
    protocol_ladder = _published_protocol_ladder(
        all_times,
        class_prediction,
        probabilities,
        radar_all,
        test_times,
        test_class,
        test_probability,
        matched_events,
        matched_detections,
        stride_seconds,
        config,
    )
    sensitivity = _brienz_event_sensitivity(
        test_times,
        test_class,
        test_probability,
        radar,
        monitored_hours,
        stride_seconds,
        config,
    )
    rms = _load_rms_average(_project_path(brienz["rms_dir"]))
    noise_column = "2.0-4.0"
    if noise_column not in rms.columns:
        raise ValueError(f"Brienz RMS does not contain {noise_column!r}.")
    matched_events["noise_2_4"] = _nearest_values(rms[noise_column], matched_events["start"])
    matched_events["size_stratum"] = pd.cut(
        matched_events["size_category"],
        bins=[float(value) for value in brienz["size_strata_edges"]],
        labels=[str(value) for value in brienz["size_strata_names"]],
        include_lowest=True,
        right=False,
    ).astype("object")
    test_rms = rms[(rms.index >= test_times.min()) & (rms.index <= test_times.max())][noise_column]
    noise_edges = [-np.inf, *test_rms.quantile(brienz["noise_strata_quantiles"]).tolist(), np.inf]
    matched_events["noise_stratum"] = pd.cut(
        matched_events["noise_2_4"],
        bins=noise_edges,
        labels=[str(value) for value in brienz["noise_strata_names"]],
        include_lowest=True,
    ).astype("object")
    if matched_events[["size_stratum", "noise_stratum"]].isna().any().any():
        raise ValueError("Every Brienz radar event must be assigned size and noise strata.")

    null_config = brienz["temporal_null"]
    temporal_null_draws, temporal_null_summary = _temporal_chance_null(
        matched_events,
        matched_detections,
        test_times,
        stride_seconds=stride_seconds,
        tolerance_seconds=float(brienz["event_match_tolerance_seconds"]),
        draws=int(null_config["draws"]),
        seed=int(null_config["seed"]),
        report_without_june15=bool(null_config["report_without_june15"]),
    )

    table = _event_table(matched_events, matched_detections, monitored_hours, config)
    bootstrap, daily = _calendar_day_bootstrap(
        matched_events,
        matched_detections,
        test_times,
        stride_seconds=stride_seconds,
        draws=int(brienz["bootstrap_draws"]),
        seed=int(brienz["bootstrap_seed"]),
    )
    leave_one_day = _leave_one_day_out(daily)
    overall_index = table.index[table["stratum_type"] == "overall"][0]
    for metric, prefix in (
        ("observed_radar_event_match_fraction", "radar_catalog_match_fraction"),
        ("unmatched_detections_per_monitored_hour", "unmatched_detections_per_hour"),
        (
            "median_support_start_offset_seconds",
            "support_start_offset_median_seconds",
        ),
        (
            "median_first_window_completion_offset_seconds",
            "first_window_completion_offset_median_seconds",
        ),
    ):
        table.loc[overall_index, f"{prefix}_day_resampling_low"] = float(
            bootstrap[metric].quantile(0.025)
        )
        table.loc[overall_index, f"{prefix}_day_resampling_high"] = float(
            bootstrap[metric].quantile(0.975)
        )
    table["bootstrap_draws"] = np.where(
        table["stratum_type"] == "overall", int(brienz["bootstrap_draws"]), np.nan
    )
    table["resampling_sensitivity_unit"] = np.where(
        table["stratum_type"] == "overall", "observed_calendar_day", ""
    )

    paths = {
        "split_metrics": output_root / "brienz_split_protocol_audit.csv",
        "split_predictions": output_root / "brienz_split_group_predictions.csv",
        "paired_split": output_root / "brienz_paired_augmentation_audit.csv",
        "paired_differences": output_root / "brienz_paired_augmentation_differences.csv",
        "partition_audit": output_root / "brienz_partition_robustness_audit.csv",
        "partition_differences": output_root / "brienz_partition_robustness_differences.csv",
        "partition_summary": output_root / "brienz_partition_robustness_summary.csv",
        "information_flow": output_root / "brienz_information_flow.csv",
        "temporal_null_draws": output_root / "brienz_temporal_null_5000.csv",
        "temporal_null_summary": output_root / "brienz_temporal_null_summary.csv",
        "episode_protocol": output_root / "brienz_episode_protocol.json",
        "events": output_root / "brienz_radar_event_matches.csv",
        "detections": output_root / "brienz_detection_episodes.csv",
        "sensitivity": output_root / "brienz_event_matching_sensitivity.csv",
        "protocol_ladder": output_root / "brienz_published_protocol_reconciliation.csv",
        "daily": output_root / "brienz_calendar_day_clusters.csv",
        "leave_one_day": output_root / "brienz_leave_one_day_out.csv",
        "bootstrap": output_root / "brienz_calendar_day_bootstrap_2000.csv",
        "table": output_root / "table_4_brienz_event_results.csv",
        "figure": output_root / "figure_5_brienz_event_replication.png",
        "summary": output_root / "brienz_event_evaluation_summary.json",
    }
    split_metrics.to_csv(paths["split_metrics"], index=False)
    split_predictions.to_csv(paths["split_predictions"], index=False)
    paired_split.to_csv(paths["paired_split"], index=False)
    paired_differences.to_csv(paths["paired_differences"], index=False)
    partition_audit.to_csv(paths["partition_audit"], index=False)
    partition_differences.to_csv(paths["partition_differences"], index=False)
    partition_summary.to_csv(paths["partition_summary"], index=False)
    information_flow.to_csv(paths["information_flow"], index=False)
    temporal_null_draws.to_csv(paths["temporal_null_draws"], index=False)
    temporal_null_summary.to_csv(paths["temporal_null_summary"], index=False)
    episode_protocol = {
        "time_standard": "UTC represented as timezone-naive pandas timestamps",
        "classification_window_seconds": float(brienz["classification_window_seconds"]),
        "released_output_stride_seconds": stride_seconds,
        "qualifying_output_rule": (
            f"argmax class equals C{c2} and P(C{c2}) >= "
            f"{float(brienz['probability_threshold']):.2f}"
        ),
        "episode_start": "start time of first qualifying classification window",
        "episode_first_decision_time": (
            "episode start plus 25.6 s; the classifier output is unavailable before "
            "the complete first window has been observed"
        ),
        "episode_end": "end of final qualifying 25.6 s classification window",
        "episode_merge_rule": (
            "Merge consecutive qualifying output timestamps only when their start-time "
            f"gap is strictly less than {float(brienz['detection_merge_gap_seconds']):g} s; "
            "this is start-to-start separation, not silent time between window supports; "
            "a larger or equal gap starts a new episode."
        ),
        "radar_eligibility_rule": (
            "A DAS episode is eligible when its support interval intersects the radar "
            f"interval expanded by +/-{float(brienz['event_match_tolerance_seconds']):g} s. "
            "Therefore a long episode can be eligible through any support overlap; duration "
            "and alternative merge/tolerance settings are reported as sensitivities."
        ),
        "boundary_distance_formula": (
            "d=radar_start-DAS_end if DAS_end<radar_start; "
            "d=DAS_start-radar_end if DAS_start>radar_end; otherwise d=0"
        ),
        "assignment_rule": (
            "Maximum-cardinality one-to-one assignment; among maximum-cardinality "
            "solutions minimize total boundary distance, then total absolute support-start "
            "offset. Rows are sorted by start/end time and exact residual ties follow "
            "chronological event and episode indices."
        ),
        "support_start_offset": (
            "DAS first-window start minus radar interval start; negative values mean the "
            "DAS support begins first and this quantity is not detection latency."
        ),
        "first_window_completion_offset": (
            "DAS first-window end minus radar interval start, equal to support-start offset "
            "plus 25.6 s. It assumes zero acquisition, processing, and telemetry delay and is "
            "not measured operational latency or warning lead time."
        ),
        "five_minute_aggregation": (
            "Used only to draw the probability overview in Figure 5; episode construction "
            "and matching use the 20.48 s released output grid."
        ),
        "june15_adjustment_primary": False,
        "partial_catalog_interpretation": True,
        "primary_result_interpretation": (
            "maximum-cardinality agreement conditional on the selected episode definition "
            "and +/-60 s tolerance"
        ),
        "sensitivity_surface": {
            "probability_thresholds": brienz["event_sensitivity"]["probability_thresholds"],
            "start_gap_seconds": brienz["event_sensitivity"]["detection_merge_gap_seconds"],
            "match_tolerance_seconds": brienz["event_sensitivity"]["event_match_tolerance_seconds"],
            "matching_modes": brienz["event_sensitivity"]["matching_modes"],
            "june15_policies": brienz["event_sensitivity"]["june15_policies"],
            "total_settings": int(len(sensitivity)),
        },
    }
    paths["episode_protocol"].write_text(
        json.dumps(episode_protocol, indent=2), encoding="utf-8"
    )
    matched_events.to_csv(paths["events"], index=False)
    matched_detections.to_csv(paths["detections"], index=False)
    sensitivity.to_csv(paths["sensitivity"], index=False)
    protocol_ladder.to_csv(paths["protocol_ladder"], index=False)
    daily.to_csv(paths["daily"], index=False)
    leave_one_day.to_csv(paths["leave_one_day"], index=False)
    bootstrap.to_csv(paths["bootstrap"], index=False)
    table.to_csv(paths["table"], index=False)
    _plot_replication(
        test_times,
        test_probability,
        matched_detections,
        matched_events,
        partition_differences,
        table,
        temporal_null_summary,
        paths["figure"],
    )

    overall = table.loc[overall_index]
    label_times = pd.to_datetime(labels_csv["time"])
    date_covered = (
        (label_times >= pd.Timestamp(brienz["train_start"]))
        & (label_times < pd.Timestamp(brienz["train_end_exclusive"]))
    ) | (
        (label_times >= pd.Timestamp(brienz["test_start"]))
        & (label_times < pd.Timestamp(brienz["test_end_exclusive"]))
    )
    date_excluded_times = label_times.loc[~date_covered]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "class_mapping": {str(key): value for key, value in brienz["class_names"].items()},
        "published_protocol": "train June 1-14; test June 15 onward",
        "test_start": str(test_times.min()),
        "test_end": str(test_times.max()),
        "prediction_stride_seconds": stride_seconds,
        "prediction_windows": int(len(test_times)),
        "monitored_hours": monitored_hours,
        "radar_events": int(overall["radar_events"]),
        "matched_radar_events": int(overall["matched_radar_events"]),
        "missed_radar_events": int(overall["missed_radar_events"]),
        "detection_episodes": int(overall["detection_episodes"]),
        "matched_detection_episodes": int(overall["matched_detection_episodes"]),
        "unmatched_detection_episodes": int(overall["unmatched_detection_episodes"]),
        "observed_radar_event_match_fraction": float(overall["observed_radar_event_match_fraction"]),
        "das_episode_radar_confirmation_fraction": float(overall["das_episode_radar_confirmation_fraction"]),
        "unmatched_detections_per_monitored_hour": float(
            overall["unmatched_detections_per_monitored_hour"]
        ),
        "detection_state_hours": float(overall["detection_state_hours"]),
        "unmatched_detection_state_hours_per_monitored_hour": float(
            overall["unmatched_detection_state_hours_per_monitored_hour"]
        ),
        "merge_gap_seconds": float(brienz["detection_merge_gap_seconds"]),
        "match_tolerance_seconds": float(brienz["event_match_tolerance_seconds"]),
        "june15_policy": "strict_no_adjustment",
        "event_sensitivity_rows": int(len(sensitivity)),
        "june15_event_fraction": float(
            daily.loc[pd.to_datetime(daily["calendar_day"]).dt.date == pd.Timestamp("2023-06-15").date(), "radar_events"].sum()
            / daily["radar_events"].sum()
        )
        if daily["radar_events"].sum()
        else np.nan,
        "bootstrap_draws": int(brienz["bootstrap_draws"]),
        "day_resampling_sensitivity_draws": int(brienz["bootstrap_draws"]),
        "day_resampling_unit": "observed_calendar_day",
        "all_augmented_views_grouped_for_grouped_and_date_protocols": True,
        "paired_augmentation_seeds": int(paired_split["seed"].nunique()),
        "paired_augmentation_same_test_rows_within_seed": True,
        "paired_same_partition_across_algorithmic_repetitions": True,
        "paired_random_seeds_are_algorithmic_repetitions_not_scientific_replicates": True,
        "paired_evaluation_view_selection": "first_released_view_per_test_group",
        "paired_class_matched_replacement_rows_fixed_across_repetitions": True,
        "paired_hyperparameters_fixed_before_evaluation": True,
        "partition_robustness_partitions": int(
            partition_audit["partition_seed"].nunique()
        ),
        "partition_robustness_removal_draws": int(
            partition_audit["removal_draw"].nunique()
        ),
        "partition_robustness_model_seed_fixed": True,
        "paired_balanced_accuracy_full_exposure_difference_mean": float(
            paired_differences.loc[
                paired_differences["exposed_protocol"]
                == "sibling_views_exposed_full",
                "balanced_accuracy_paired_difference",
            ].mean()
        ),
        "paired_balanced_accuracy_size_matched_difference_mean": float(
            paired_differences.loc[
                paired_differences["exposed_protocol"]
                == "sibling_views_exposed_size_matched",
                "balanced_accuracy_paired_difference",
            ].mean()
        ),
        "all_published_date_test_labels_on_or_after_june15": True,
        "published_date_excluded_label_groups": int((~date_covered).sum()),
        "published_date_excluded_label_times": [str(value) for value in date_excluded_times],
        "event_matching_is_maximum_cardinality_then_boundary_distance_then_support_offset_and_row_order_invariant": True,
        "event_matching_timing_fields": [
            "support_start_offset_seconds",
            "first_window_completion_offset_seconds",
        ],
        "support_start_offset_median_seconds": float(
            overall["support_start_offset_median_seconds"]
        ),
        "first_window_completion_offset_median_seconds": float(
            overall["first_window_completion_offset_median_seconds"]
        ),
        "radar_events_with_multiple_eligible_episodes": int(overall["radar_events_with_multiple_eligible_episodes"]),
        "das_episodes_with_multiple_eligible_events": int(overall["das_episodes_with_multiple_eligible_events"]),
        "maximum_achievable_radar_match_fraction_under_episode_definition": float(
            matched_events["matched"].mean()
        ),
        "temporal_null_draws": int(null_config["draws"]),
        "temporal_null_shift_unit": str(null_config["shift_unit"]),
        "temporal_null_all_days_empirical_exceedance_probability": float(
            temporal_null_summary.loc[
                (temporal_null_summary["policy"] == "all_test_days")
                & (temporal_null_summary["stratum"] == "all"),
                "empirical_exceedance_probability",
            ].iloc[0]
        ),
        "temporal_null_without_june15_empirical_exceedance_probability": float(
            temporal_null_summary.loc[
                (temporal_null_summary["policy"] == "excluding_2023_06_15")
                & (temporal_null_summary["stratum"] == "all"),
                "empirical_exceedance_probability",
            ].iloc[0]
        ),
        "downstream_estimand": (
            "sibling exposure effects within the released representation table; "
            "upstream representation exposure remains unresolved"
        ),
        "claim_boundary": (
            "Brienz is second-dataset, episode-level triangulation of the evaluation critique. "
            "Calendar-day intervals describe the observed monitored days and are not a "
            "claim of universal deployment performance."
        ),
        "outputs": {name: str(path) for name, path in paths.items() if name != "summary"},
    }
    paths["summary"].write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    app()
