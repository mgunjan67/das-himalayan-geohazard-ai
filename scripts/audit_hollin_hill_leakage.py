from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from das_geohazard.evaluation_audit import (
    binary_descriptive_metrics,
    collapse_to_unique_timestamps,
    duration_hours,
    iter_purged_time_blocks,
    timestamp_overlap,
)

app = typer.Typer()

RAIN_FEATURES = ["rainfall_mm_30min", "rain_1h_mm", "rain_6h_mm", "rain_24h_mm"]
INVARIANT_COLUMNS = [*RAIN_FEATURES, "phase", "target"]


def _read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _linear_model(columns: list[str]) -> Pipeline:
    return Pipeline(
        [
            (
                "prepare",
                ColumnTransformer(
                    [
                        (
                            "numeric",
                            Pipeline(
                                [
                                    ("impute", SimpleImputer(strategy="median")),
                                    ("scale", StandardScaler()),
                                ]
                            ),
                            columns,
                        )
                    ],
                    remainder="drop",
                ),
            ),
            ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)),
        ]
    )


def _clock_models(config: dict[str, Any]) -> dict[str, object]:
    clock = config["hollin_hill"]["clock_probes"]
    return {
        "clock_linear": Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)),
            ]
        ),
        "clock_cubic_spline": Pipeline(
            [
                (
                    "spline",
                    SplineTransformer(
                        n_knots=int(clock["spline_knots"]),
                        degree=int(clock["spline_degree"]),
                        include_bias=False,
                    ),
                ),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)),
            ]
        ),
        "clock_tree": DecisionTreeClassifier(
            max_depth=int(clock["tree_max_depth"]),
            min_samples_leaf=int(clock["tree_min_samples_leaf"]),
            class_weight="balanced",
            random_state=42,
        ),
        "clock_1nn": Pipeline(
            [("scale", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=1))]
        ),
    }


def _probability(model: object, frame: pd.DataFrame | np.ndarray) -> np.ndarray:
    probability = model.predict_proba(frame)
    classes = np.asarray(model.classes_ if hasattr(model, "classes_") else model[-1].classes_)
    positive = int(np.flatnonzero(classes == 1)[0])
    return probability[:, positive]


def _metric_row(
    *,
    protocol: str,
    model: str,
    train_rows: int,
    test_rows: int,
    train_times: int,
    test_times: int,
    overlap_times: int,
    target: np.ndarray,
    probability: np.ndarray,
    estimand: str,
    block_id: int | str = "",
) -> dict[str, object]:
    return {
        "protocol": protocol,
        "model": model,
        "block_id": block_id,
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "train_unique_timestamps": int(train_times),
        "test_unique_timestamps": int(test_times),
        "overlap_unique_timestamps": int(overlap_times),
        "test_positive_fraction": float(np.mean(target)) if len(target) else np.nan,
        **binary_descriptive_metrics(target, probability),
        "estimand": estimand,
    }


def _naive_section_protocol(
    frame: pd.DataFrame, config: dict[str, Any]
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    train = frame[frame["section"].isin([1, 2, 3, 4])].copy()
    test = frame[frame["section"] == 6].copy()
    train_times = pd.DatetimeIndex(train["window_end"].unique())
    test_times = pd.DatetimeIndex(test["window_end"].unique())
    overlap = timestamp_overlap(train_times, test_times)
    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []

    rainfall_model = _linear_model(RAIN_FEATURES)
    rainfall_model.fit(train[RAIN_FEATURES], train["target"])
    rainfall_probability = _probability(rainfall_model, test[RAIN_FEATURES])
    rows.append(
        _metric_row(
            protocol="naive_section_split",
            model="rainfall_logistic",
            train_rows=len(train),
            test_rows=len(test),
            train_times=len(train_times),
            test_times=len(test_times),
            overlap_times=len(overlap),
            target=test["target"].to_numpy(),
            probability=rainfall_probability,
            estimand="same_timestamp_section_reconstruction",
        )
    )
    prediction = test[["section", "window_end", "phase", "target"]].copy()
    prediction["protocol"] = "naive_section_split"
    prediction["model"] = "rainfall_logistic"
    prediction["probability"] = rainfall_probability
    predictions.append(prediction)

    clock_x_train = train[["hours_since_record_start"]].to_numpy()
    clock_x_test = test[["hours_since_record_start"]].to_numpy()
    for name, template in _clock_models(config).items():
        model = clone(template)
        model.fit(clock_x_train, train["target"])
        probability = _probability(model, clock_x_test)
        rows.append(
            _metric_row(
                protocol="naive_section_split",
                model=name,
                train_rows=len(train),
                test_rows=len(test),
                train_times=len(train_times),
                test_times=len(test_times),
                overlap_times=len(overlap),
                target=test["target"].to_numpy(),
                probability=probability,
                estimand="same_timestamp_section_reconstruction",
            )
        )
        prediction = test[["section", "window_end", "phase", "target"]].copy()
        prediction["protocol"] = "naive_section_split"
        prediction["model"] = name
        prediction["probability"] = probability
        predictions.append(prediction)

    target_by_time = train.groupby("window_end")["target"].first().to_dict()
    oracle_probability = test["window_end"].map(target_by_time).astype(float).to_numpy()
    if np.isnan(oracle_probability).any():
        raise ValueError("Timestamp oracle encountered a test time absent from training.")
    rows.append(
        _metric_row(
            protocol="naive_section_split",
            model="timestamp_lookup_oracle",
            train_rows=len(train),
            test_rows=len(test),
            train_times=len(train_times),
            test_times=len(test_times),
            overlap_times=len(overlap),
            target=test["target"].to_numpy(),
            probability=oracle_probability,
            estimand="diagnostic_of_same_time_label_exposure",
        )
    )
    prediction = test[["section", "window_end", "phase", "target"]].copy()
    prediction["protocol"] = "naive_section_split"
    prediction["model"] = "timestamp_lookup_oracle"
    prediction["probability"] = oracle_probability
    predictions.append(prediction)
    return rows, predictions


def _descriptive_protocol(
    unique: pd.DataFrame, config: dict[str, Any]
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    model_inputs: list[tuple[str, object, pd.DataFrame | np.ndarray]] = [
        ("rainfall_logistic", _linear_model(RAIN_FEATURES), unique[RAIN_FEATURES]),
    ]
    clock_x = unique[["hours_since_record_start"]].to_numpy()
    model_inputs.extend((name, model, clock_x) for name, model in _clock_models(config).items())
    for name, template, values in model_inputs:
        model = clone(template)
        model.fit(values, unique["target"])
        probability = _probability(model, values)
        rows.append(
            _metric_row(
                protocol="single_trajectory_descriptive_fit",
                model=name,
                train_rows=len(unique),
                test_rows=len(unique),
                train_times=len(unique),
                test_times=len(unique),
                overlap_times=len(unique),
                target=unique["target"].to_numpy(),
                probability=probability,
                estimand="conditional_phase_separability_on_observed_trajectory",
            )
        )
        prediction = unique[["window_end", "phase", "target"]].copy()
        prediction["section"] = "unique_timestamp"
        prediction["protocol"] = "single_trajectory_descriptive_fit"
        prediction["model"] = name
        prediction["probability"] = probability
        predictions.append(prediction)
    return rows, predictions


def _blocked_protocol(
    unique: pd.DataFrame, config: dict[str, Any]
) -> tuple[list[dict[str, object]], list[pd.DataFrame], list[dict[str, object]]]:
    blocked = config["hollin_hill"]["blocked_time"]
    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    support_rows: list[dict[str, object]] = []
    templates: dict[str, tuple[object, list[str]]] = {
        "rainfall_logistic": (_linear_model(RAIN_FEATURES), RAIN_FEATURES),
        "clock_cubic_spline": (
            _clock_models(config)["clock_cubic_spline"],
            ["hours_since_record_start"],
        ),
        "clock_tree": (_clock_models(config)["clock_tree"], ["hours_since_record_start"]),
    }
    purge_values = [
        float(value)
        for value in blocked.get("purge_sensitivity_minutes", [blocked["purge_minutes"]])
    ]
    primary_purge = float(blocked["purge_minutes"])
    for purge_minutes in purge_values:
        protocol = (
            "purged_6h_block_sensitivity"
            if purge_minutes == primary_purge
            else f"purged_6h_block_sensitivity_{purge_minutes:g}min"
        )
        for block in iter_purged_time_blocks(
            unique,
            timestamp_column="window_end",
            block_hours=float(blocked["block_hours"]),
            purge_minutes=purge_minutes,
        ):
            train = unique.iloc[block.train_index]
            test = unique.iloc[block.test_index]
            support_rows.append(
                {
                    "protocol": protocol,
                    "purge_minutes": purge_minutes,
                    "purge_hours": purge_minutes / 60.0,
                    "removes_endpoint_and_sequence_overlap": True,
                    "removes_full_24h_rainfall_support_overlap": purge_minutes >= 1440.0,
                    "block_id": block.block_id,
                    "test_start": block.test_start,
                    "test_end": block.test_end,
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "train_positive": int(train["target"].sum()),
                    "test_positive": int(test["target"].sum()),
                    "train_has_both_classes": bool(train["target"].nunique() == 2),
                    "test_has_both_classes": bool(test["target"].nunique() == 2),
                }
            )
            if train["target"].nunique() < 2:
                continue
            for name, (template, columns) in templates.items():
                model = clone(template)
                train_x: pd.DataFrame | np.ndarray = train[columns]
                test_x: pd.DataFrame | np.ndarray = test[columns]
                if columns == ["hours_since_record_start"]:
                    train_x = train_x.to_numpy()
                    test_x = test_x.to_numpy()
                model.fit(train_x, train["target"])
                probability = _probability(model, test_x)
                metric = _metric_row(
                    protocol=protocol,
                    model=name,
                    block_id=block.block_id,
                    train_rows=len(train),
                    test_rows=len(test),
                    train_times=len(train),
                    test_times=len(test),
                    overlap_times=0,
                    target=test["target"].to_numpy(),
                    probability=probability,
                    estimand="within_storm_time_block_sensitivity_not_event_generalization",
                )
                metric["purge_minutes"] = purge_minutes
                metric["purge_hours"] = purge_minutes / 60.0
                rows.append(metric)
                prediction = test[["window_end", "phase", "target"]].copy()
                prediction["section"] = "unique_timestamp"
                prediction["protocol"] = protocol
                prediction["model"] = name
                prediction["block_id"] = block.block_id
                prediction["purge_minutes"] = purge_minutes
                prediction["probability"] = probability
                predictions.append(prediction)
    return rows, predictions, support_rows


def _plot(metrics: pd.DataFrame, counts: pd.DataFrame, output: Path) -> None:
    naive = metrics[metrics["protocol"] == "naive_section_split"].copy()
    blocked = metrics[
        (metrics["protocol"] == "purged_6h_block_sensitivity")
        & metrics["average_precision"].notna()
    ].copy()
    order = [
        "rainfall_logistic",
        "clock_linear",
        "clock_cubic_spline",
        "clock_tree",
        "clock_1nn",
        "timestamp_lookup_oracle",
    ]
    labels = {
        "rainfall_logistic": "Rainfall\nlogistic",
        "clock_linear": "Linear\nclock",
        "clock_cubic_spline": "Spline\nclock",
        "clock_tree": "Clock\ntree",
        "clock_1nn": "Clock\n1-NN",
        "timestamp_lookup_oracle": "Timestamp\noracle",
    }
    fig = plt.figure(figsize=(13.5, 4.9), constrained_layout=True)
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[0.13, 1.0],
        width_ratios=[0.8, 1.65, 1.35],
    )
    legend_axis = fig.add_subplot(grid[0, :])
    legend_axis.axis("off")
    axes = [fig.add_subplot(grid[1, index]) for index in range(3)]
    count_values = [
        int(counts.loc[0, "section_rows"]),
        int(counts.loc[0, "unique_sequence_endpoints"]),
    ]
    axes[0].bar(["Section\nrows", "Unique\ntimes"], count_values, color=["#be123c", "#0f766e"])
    axes[0].set_ylabel("Observations")
    axes[0].set_title("a  Repeated rows", loc="left", fontweight="bold")
    for idx, value in enumerate(count_values):
        axes[0].text(idx, value, f"{value:,}", ha="center", va="bottom", fontsize=9)

    x = np.arange(len(order))
    ap = [float(naive.loc[naive["model"] == name, "average_precision"].iloc[0]) for name in order]
    ba = [float(naive.loc[naive["model"] == name, "balanced_accuracy"].iloc[0]) for name in order]
    axes[1].bar(x - 0.18, ap, width=0.36, label="Average precision", color="#2563eb")
    axes[1].bar(x + 0.18, ba, width=0.36, label="Balanced accuracy", color="#f59e0b")
    axes[1].set_xticks(x, [labels[name] for name in order])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("b  Same-time probes", loc="left", fontweight="bold")
    handles, legend_labels = axes[1].get_legend_handles_labels()
    legend_axis.legend(
        handles,
        legend_labels,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=10,
    )

    if not blocked.empty:
        blocked_models = ["rainfall_logistic", "clock_cubic_spline", "clock_tree"]
        colors = {"rainfall_logistic": "#2563eb", "clock_cubic_spline": "#0f766e", "clock_tree": "#f59e0b"}
        for idx, name in enumerate(blocked_models):
            group = blocked[blocked["model"] == name]
            axes[2].scatter(
                np.full(len(group), idx),
                group["average_precision"],
                color=colors[name],
                s=28,
                alpha=0.8,
                edgecolor="white",
                linewidth=0.4,
            )
        axes[2].set_xticks(range(len(blocked_models)), [labels[name] for name in blocked_models])
    axes[2].set_ylim(0, 1.08)
    axes[2].set_ylabel("Average precision")
    axes[2].set_title("c  Purged 6 h blocks", loc="left", fontweight="bold")
    axes[2].text(
        0.98,
        0.97,
        f"n={blocked['block_id'].nunique()} eligible folds",
        transform=axes[2].transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(labelsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=500)
    plt.close(fig)


def _benchmark_specification(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    unique = frame.drop_duplicates("window_end").sort_values("window_end")
    label_rows = (
        unique.groupby(["phase", "target"], as_index=False)
        .agg(
            interval_start=("window_end", "min"),
            interval_end=("window_end", "max"),
            unique_endpoints=("window_end", "size"),
        )
        .sort_values("interval_start")
    )
    label_rows["section_rows"] = label_rows["unique_endpoints"] * int(frame["section"].nunique())
    label_rows["label_scope"] = "global_same_label_for_all_sections_at_endpoint"
    specification = {
        "status": "illustrative_derived_benchmark_constructed_within_this_project",
        "public_precedent": "none; not attributed to the Hollin Hill field-study authors",
        "sequence_endpoint_semantics": "phase and binary target are assigned from the final timestamp of each trailing 30 min sequence",
        "sequence_length": 6,
        "constituent_frame_duration_minutes": 5,
        "sequence_stride_minutes": 5,
        "positive_phases": [
            "head_scarp_initiation",
            "rupture_triggering",
            "retrogression_and_peak_deformation",
        ],
        "input_feature_families": {
            "das_per_frame": [
                "rms", "mean_abs", "p95_abs", "p99_abs", "max_abs",
                "channel_energy_mean", "channel_energy_std", "channel_energy_p95",
                "channel_mean_spread", "temporal_diff_rms",
            ],
            "global_rain_at_endpoint": [
                "rainfall_mm_30min", "rain_1h_mm", "rain_6h_mm", "rain_24h_mm"
            ],
        },
        "split": {
            "fit_sections": [1, 2, 3, 4],
            "validation_section": 5,
            "evaluation_section": 6,
            "section_5_role": "validation and epoch/model selection",
        },
        "actual_model": {
            "name": "TemporalAttentionCNNGRU",
            "source": "scripts/train_hollin_hill_sequence_model.py",
            "frame_embedding_dimension": 48,
            "epochs": 6,
            "batch_size": 32,
            "optimizer": "AdamW",
            "weight_decay": 0.0001,
            "random_seed": 42,
            "classification_threshold": 0.5,
            "selection": "best validation average precision on section 5",
        },
        "estimand": "same-event cross-section phase reconstruction; not future-event warning performance",
    }
    return label_rows, specification


@app.command()
def main(
    config_path: Path = typer.Option(
        Path("configs/engineering_geology_revision.yaml"), "--config"
    ),
) -> None:
    config = _read_config(config_path)
    hollin = config["hollin_hill"]
    output_root = Path(config["revision"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(hollin["sequence_metadata_csv"], parse_dates=["window_start", "window_end"])
    frame = frame.sort_values(["window_end", "section"]).reset_index(drop=True)
    record_start = frame["window_end"].min()
    frame["hours_since_record_start"] = (
        frame["window_end"] - record_start
    ).dt.total_seconds() / 3600.0
    unique = collapse_to_unique_timestamps(
        frame,
        timestamp_column="window_end",
        invariant_columns=INVARIANT_COLUMNS,
    )

    naive_rows, naive_predictions = _naive_section_protocol(frame, config)
    descriptive_rows, descriptive_predictions = _descriptive_protocol(unique, config)
    blocked_rows, blocked_predictions, support_rows = _blocked_protocol(unique, config)
    metrics = pd.DataFrame([*naive_rows, *descriptive_rows, *blocked_rows])
    predictions = pd.concat(
        [*naive_predictions, *descriptive_predictions, *blocked_predictions], ignore_index=True
    )
    support = pd.DataFrame(support_rows)
    label_definition, benchmark_specification = _benchmark_specification(frame)
    actual_metrics_path = Path("reports/metrics/hollin_hill_sequence_metrics.csv")
    actual_metrics = pd.read_csv(actual_metrics_path) if actual_metrics_path.exists() else pd.DataFrame()

    train_times = frame.loc[frame["section"].isin([1, 2, 3, 4]), "window_end"]
    test_times = frame.loc[frame["section"] == 6, "window_end"]
    overlap = timestamp_overlap(train_times, test_times)
    record_hours = duration_hours(pd.Timestamp(hollin["calibration_start"]), pd.Timestamp(hollin["record_end"]))
    counts = pd.DataFrame(
        [
            {
                "dataset": "Hollin Hill",
                "events": 1,
                "storms": 1,
                "monitored_hours": record_hours,
                "cable_sections": int(frame["section"].nunique()),
                "section_rows": int(len(frame)),
                "unique_sequence_endpoints": int(len(unique)),
                "train_test_timestamp_overlap": int(len(overlap)),
                "test_unique_timestamps": int(pd.DatetimeIndex(test_times).nunique()),
                "overlapping_frames_per_sequence": 5,
                "frames_per_sequence": 6,
                "successive_sequence_overlap_fraction": 5.0 / 6.0,
                "interpretation": "six section-indexed observations share each timestamp, target, and global covariates; DAS features differ by section",
            }
        ]
    )

    paths = {
        "counts": output_root / "table_1_hollin_independence_counts.csv",
        "metrics": output_root / "table_2_hollin_leakage_ladder.csv",
        "predictions": output_root / "hollin_leakage_predictions.csv",
        "block_support": output_root / "hollin_block_support.csv",
        "label_definition": output_root / "hollin_derived_benchmark_labels.csv",
        "benchmark_specification": output_root / "hollin_derived_benchmark_specification.json",
        "actual_model_metrics": output_root / "hollin_actual_sequence_model_metrics.csv",
        "figure": output_root / "figure_2_leakage_ladder.png",
        "summary": output_root / "hollin_leakage_summary.json",
    }
    counts.to_csv(paths["counts"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    predictions.to_csv(paths["predictions"], index=False)
    support.to_csv(paths["block_support"], index=False)
    label_definition.to_csv(paths["label_definition"], index=False)
    paths["benchmark_specification"].write_text(
        json.dumps(benchmark_specification, indent=2), encoding="utf-8"
    )
    actual_metrics.to_csv(paths["actual_model_metrics"], index=False)
    _plot(metrics, counts, paths["figure"])
    naive_oracle = metrics[
        (metrics["protocol"] == "naive_section_split")
        & (metrics["model"] == "timestamp_lookup_oracle")
    ].iloc[0]
    purge_summary = []
    for purge_minutes, group in support.groupby("purge_minutes", sort=True):
        purge_summary.append(
            {
                "purge_minutes": float(purge_minutes),
                "blocks": int(len(group)),
                "train_blocks_with_both_classes": int(group["train_has_both_classes"].sum()),
                "test_blocks_with_both_classes": int(group["test_has_both_classes"].sum()),
                "removes_full_24h_rainfall_support_overlap": bool(
                    group["removes_full_24h_rainfall_support_overlap"].all()
                ),
            }
        )
    primary_support = support[
        support["purge_minutes"] == float(hollin["blocked_time"]["purge_minutes"])
    ]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "counts": counts.iloc[0].to_dict(),
        "timestamp_oracle_average_precision": float(naive_oracle["average_precision"]),
        "timestamp_oracle_balanced_accuracy": float(naive_oracle["balanced_accuracy"]),
        "blocked_folds": int(len(primary_support)),
        "blocked_folds_with_two_test_classes": int(
            primary_support["test_has_both_classes"].sum()
        ),
        "purge_sensitivity": purge_summary,
        "claim_boundary": (
            "All Hollin metrics are conditional descriptions of one event. The section split "
            "estimates same-time sensor-section phase reconstruction, not future-event performance."
        ),
        "outputs": {name: str(path) for name, path in paths.items() if name != "summary"},
    }
    paths["summary"].write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    app()
