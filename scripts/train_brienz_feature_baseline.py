from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

app = typer.Typer()


def _load_group_features(labels_csv: Path, labelled_npz: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    labels_df = pd.read_csv(labels_csv, parse_dates=["time"]).sort_values("index").reset_index(drop=True)
    package = np.load(labelled_npz, allow_pickle=False)
    features = package["features"]
    labels = package["labels"]

    if len(features) % len(labels_df) != 0:
        raise ValueError(
            f"Feature rows ({len(features)}) are not a whole-number multiple of label rows ({len(labels_df)})."
        )
    views_per_label = len(features) // len(labels_df)
    expected_labels = np.repeat(labels_df["label"].to_numpy(), views_per_label)
    if not np.array_equal(labels, expected_labels):
        raise ValueError(
            "The feature-package labels do not match labels.csv repeated by the inferred views per label."
        )

    grouped = features.reshape(len(labels_df), views_per_label, features.shape[1]).mean(axis=1)
    labels_df["views_per_label"] = views_per_label
    return grouped.astype(np.float32, copy=False), labels_df["label"].to_numpy(), labels_df


def _models(random_seed: int) -> dict[str, Pipeline | ExtraTreesClassifier]:
    return {
        "sgd_log_loss": Pipeline(
            [
                ("scale", StandardScaler(with_mean=False)),
                (
                    "model",
                    SGDClassifier(
                        loss="log_loss",
                        penalty="elasticnet",
                        alpha=1e-4,
                        l1_ratio=0.05,
                        class_weight="balanced",
                        max_iter=3000,
                        tol=1e-4,
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=-1,
        ),
    }


def _predict(model: object, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    pred = model.predict(x)
    prob = model.predict_proba(x) if hasattr(model, "predict_proba") else None
    return pred, prob


def _metric_row(
    protocol: str,
    model_name: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob: np.ndarray | None,
    classes: np.ndarray,
    fold: int | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "protocol": protocol,
        "model": model_name,
        "split": split,
        "fold": fold if fold is not None else "",
        "n_rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=classes, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=classes, zero_division=0)),
    }
    if prob is not None:
        row["log_loss"] = float(log_loss(y_true, prob, labels=classes))
    else:
        row["log_loss"] = np.nan
    for label in classes:
        row[f"support_c{label}"] = int(np.sum(y_true == label))
    return row


def _prediction_frame(
    labels_df: pd.DataFrame,
    indices: Iterable[int],
    protocol: str,
    model_name: str,
    split: str,
    y_pred: np.ndarray,
    prob: np.ndarray | None,
    fold: int | None = None,
) -> pd.DataFrame:
    idx = np.array(list(indices), dtype=int)
    frame = labels_df.iloc[idx][["index", "time", "label"]].copy()
    frame["protocol"] = protocol
    frame["model"] = model_name
    frame["split"] = split
    frame["fold"] = fold if fold is not None else ""
    frame["prediction"] = y_pred
    if prob is not None:
        for class_idx in range(prob.shape[1]):
            frame[f"prob_c{class_idx}"] = prob[:, class_idx]
    return frame


def _temporal_split(labels_df: pd.DataFrame, train_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    ordered = labels_df.sort_values("time").index.to_numpy()
    split_at = int(round(len(ordered) * train_fraction))
    split_at = max(1, min(split_at, len(ordered) - 1))
    return ordered[:split_at], ordered[split_at:]


def _plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray, output: Path, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    image = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(np.arange(len(classes)), [f"C{label}" for label in classes])
    ax.set_yticks(np.arange(len(classes)), [f"C{label}" for label in classes])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Recall-normalized fraction")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


@app.command()
def main(
    labels_csv: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/output/labels/labels.csv"),
        "--labels-csv",
    ),
    labelled_npz: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/output/labels/labelled_features_15views.npz"),
        "--labelled-npz",
    ),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/brienz_feature_baseline_metrics.csv"),
        "--metrics-output",
    ),
    predictions_output: Path = typer.Option(
        Path("reports/metrics/brienz_feature_baseline_predictions.csv"),
        "--predictions-output",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/brienz_feature_baseline_summary.json"),
        "--summary-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/brienz_feature_baseline_confusion_matrix.png"),
        "--figure-output",
    ),
    model_output_dir: Path = typer.Option(
        Path("models/checkpoints/brienz_feature_baseline"),
        "--model-output-dir",
    ),
    folds: int = typer.Option(5, "--folds", min=2),
    temporal_train_fraction: float = typer.Option(0.7, "--temporal-train-fraction", min=0.1, max=0.9),
    random_seed: int = typer.Option(42, "--random-seed"),
) -> None:
    x, y, labels_df = _load_group_features(labels_csv, labelled_npz)
    classes = np.sort(np.unique(y))
    if len(classes) < 2:
        raise ValueError("At least two classes are required for a supervised benchmark.")

    metrics_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    models = _models(random_seed)

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_seed)
    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(x, y), start=1):
        for model_name, model_template in models.items():
            model = clone(model_template)
            model.fit(x[train_idx], y[train_idx])
            pred, prob = _predict(model, x[test_idx])
            metrics_rows.append(
                _metric_row("stratified_label_cv", model_name, "test", y[test_idx], pred, prob, classes, fold_idx)
            )
            prediction_frames.append(
                _prediction_frame(labels_df, test_idx, "stratified_label_cv", model_name, "test", pred, prob, fold_idx)
            )

    temporal_train, temporal_test = _temporal_split(labels_df, temporal_train_fraction)
    for model_name, model_template in models.items():
        model = clone(model_template)
        model.fit(x[temporal_train], y[temporal_train])
        pred, prob = _predict(model, x[temporal_test])
        metrics_rows.append(
            _metric_row("temporal_holdout", model_name, "test", y[temporal_test], pred, prob, classes)
        )
        prediction_frames.append(
            _prediction_frame(labels_df, temporal_test, "temporal_holdout", model_name, "test", pred, prob)
        )

    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)

    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    model_output_dir.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(metrics_output, index=False)
    predictions.to_csv(predictions_output, index=False)

    cv_summary = (
        metrics[metrics["protocol"] == "stratified_label_cv"]
        .groupby("model")[["balanced_accuracy", "macro_f1", "weighted_f1", "log_loss"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    cv_summary.columns = ["_".join(str(part) for part in column if part) for column in cv_summary.columns]
    best_model_name = str(
        cv_summary.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]["model"]
    )
    best_model = _models(random_seed)[best_model_name]
    best_model.fit(x, y)
    model_path = model_output_dir / f"{best_model_name}_all_label_groups.joblib"
    joblib.dump(
        {
            "model": best_model,
            "classes": classes.tolist(),
            "feature_source": str(labelled_npz),
            "label_source": str(labels_csv),
            "feature_aggregation": "mean over 15 views per manual label",
            "caveat": "Fitted on all Brienz labeled groups for reuse after benchmark selection.",
        },
        model_path,
    )

    best_predictions = predictions[
        (predictions["protocol"] == "stratified_label_cv") & (predictions["model"] == best_model_name)
    ]
    _plot_confusion(
        best_predictions["label"].to_numpy(),
        best_predictions["prediction"].to_numpy(),
        classes,
        figure_output,
        f"Brienz grouped-feature CV: {best_model_name}",
    )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "labels_csv": str(labels_csv),
        "labelled_npz": str(labelled_npz),
        "n_manual_label_groups": int(len(labels_df)),
        "views_per_label": int(labels_df["views_per_label"].iloc[0]),
        "feature_shape_after_view_mean": [int(value) for value in x.shape],
        "classes": [int(label) for label in classes],
        "class_counts": {str(int(label)): int(np.sum(y == label)) for label in classes},
        "protocols": {
            "stratified_label_cv": f"{folds}-fold stratified CV over manual label groups after view aggregation",
            "temporal_holdout": (
                f"first {temporal_train_fraction:.0%} of manual labels by time for training, "
                f"last {1 - temporal_train_fraction:.0%} for testing"
            ),
        },
        "best_cv_model": best_model_name,
        "saved_model": str(model_path),
        "cv_summary": cv_summary.to_dict(orient="records"),
        "temporal_holdout": metrics[metrics["protocol"] == "temporal_holdout"].to_dict(orient="records"),
        "caveats": [
            "Class names are retained as C0-C3 until source metadata defines their physical meaning.",
            "The 15 feature views per manual label are averaged before splitting to avoid view leakage.",
            "This is Brienz rock-slope event classification/transfer evidence, not direct Hollin Hill warning lead-time validation.",
        ],
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote Brienz metrics: {metrics_output}")
    print(f"Wrote Brienz predictions: {predictions_output}")
    print(f"Wrote Brienz summary: {summary_output}")
    print(f"Wrote confusion matrix: {figure_output}")
    print(f"Wrote best model: {model_path}")
    print(cv_summary.to_string(index=False))
    print(metrics[metrics["protocol"] == "temporal_holdout"].to_string(index=False))


if __name__ == "__main__":
    app()
