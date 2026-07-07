from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import typer
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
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

DAS_FEATURES = [
    "rms",
    "mean_abs",
    "p95_abs",
    "p99_abs",
    "max_abs",
    "channel_energy_mean",
    "channel_energy_std",
    "channel_energy_p95",
    "channel_mean_spread",
    "temporal_diff_rms",
]

RAIN_FEATURES = [
    "rainfall_mm_30min",
    "rain_1h_mm",
    "rain_6h_mm",
    "rain_24h_mm",
]

POSITIVE_PHASES = {
    "head_scarp_initiation",
    "rupture_triggering",
    "retrogression_and_peak_deformation",
}


def _load_phase_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for phase in config["phase_definitions"]:
        phase["start"] = pd.Timestamp(phase["start"])
        phase["end"] = pd.Timestamp(phase["end"])
    return config


def _assign_phase(timestamps: pd.Series, phases: list[dict[str, Any]]) -> pd.Series:
    assigned = pd.Series("unlabeled", index=timestamps.index, dtype=object)
    for phase in phases:
        mask = (timestamps >= phase["start"]) & (timestamps < phase["end"])
        assigned.loc[mask] = phase["name"]
    return assigned


def _models(random_seed: int) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingClassifier(max_iter=200, random_state=random_seed)),
            ]
        ),
    }


def _metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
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


@app.command()
def main(
    features: Path = typer.Option(Path("data/processed/hollin_hill/window_features_60s.csv"), "--features"),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    output_dir: Path = typer.Option(Path("models/checkpoints/hollin_hill_ml"), "--output-dir"),
    metrics_output: Path = typer.Option(Path("reports/metrics/hollin_hill_ml_metrics.csv"), "--metrics-output"),
    predictions_output: Path = typer.Option(Path("reports/metrics/hollin_hill_ml_predictions.csv"), "--predictions-output"),
    train_sections: str = typer.Option("1,2,3,4", "--train-sections"),
    validation_sections: str = typer.Option("5", "--validation-sections"),
    test_sections: str = typer.Option("6", "--test-sections"),
    random_seed: int = typer.Option(42, "--random-seed"),
) -> None:
    config = _load_phase_config(phase_config)
    df = pd.read_csv(features, parse_dates=["window_start", "window_end"])
    if "valid_fraction" in df.columns:
        df = df[df["valid_fraction"] >= 0.5].copy()
    df["phase"] = _assign_phase(df["window_end"], config["phase_definitions"])
    df = df[df["phase"] != "unlabeled"].copy()
    df["target"] = df["phase"].isin(POSITIVE_PHASES).astype(int)

    train_ids = {int(x.strip()) for x in train_sections.split(",") if x.strip()}
    val_ids = {int(x.strip()) for x in validation_sections.split(",") if x.strip()}
    test_ids = {int(x.strip()) for x in test_sections.split(",") if x.strip()}

    splits = {
        "train": df[df["section"].isin(train_ids)],
        "validation": df[df["section"].isin(val_ids)],
        "test": df[df["section"].isin(test_ids)],
    }
    for split_name, split_df in splits.items():
        if split_df.empty:
            raise ValueError(f"{split_name} split is empty.")
        if split_name == "train" and split_df["target"].nunique() < 2:
            raise ValueError("Training split must contain both target classes.")

    feature_sets = {
        "das_only": DAS_FEATURES,
        "das_rain": DAS_FEATURES + RAIN_FEATURES,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    prediction_frames = []
    for feature_set_name, columns in feature_sets.items():
        x_train = splits["train"][columns]
        y_train = splits["train"]["target"].to_numpy()
        for model_name, model in _models(random_seed).items():
            model.fit(x_train, y_train)
            model_path = output_dir / f"{feature_set_name}_{model_name}.joblib"
            joblib.dump(
                {
                    "model": model,
                    "feature_columns": columns,
                    "feature_set": feature_set_name,
                    "model_name": model_name,
                    "target": "positive phases: " + ", ".join(sorted(POSITIVE_PHASES)),
                    "split": {
                        "train_sections": sorted(train_ids),
                        "validation_sections": sorted(val_ids),
                        "test_sections": sorted(test_ids),
                    },
                },
                model_path,
            )
            for split_name in ("validation", "test"):
                split_df = splits[split_name]
                prob = model.predict_proba(split_df[columns])[:, 1]
                y_true = split_df["target"].to_numpy()
                row = {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "split": split_name,
                    "model_path": str(model_path),
                    "n_rows": int(len(split_df)),
                    "positive_fraction": float(np.mean(y_true)),
                    **_metrics(y_true, prob),
                }
                rows.append(row)
                pred_frame = split_df[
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
                pred_frame["feature_set"] = feature_set_name
                pred_frame["model"] = model_name
                pred_frame["split"] = split_name
                pred_frame["probability"] = prob
                prediction_frames.append(pred_frame)

    metrics = pd.DataFrame(rows).sort_values(["split", "average_precision", "f1"], ascending=[True, False, False])
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics.to_csv(metrics_output, index=False)
    predictions.to_csv(predictions_output, index=False)

    best = metrics[metrics["split"] == "validation"].iloc[0]
    summary = {
        "best_validation_model": best.to_dict(),
        "feature_sets": feature_sets,
        "positive_phases": sorted(POSITIVE_PHASES),
        "split": {
            "train_sections": sorted(train_ids),
            "validation_sections": sorted(val_ids),
            "test_sections": sorted(test_ids),
        },
        "caveat": "Section-held-out benchmark; event timing is shared across sections, so this is not a fully independent site/event validation.",
    }
    (metrics_output.parent / "hollin_hill_ml_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote ML metrics: {metrics_output}")
    print(f"Wrote ML predictions: {predictions_output}")
    print(f"Wrote models: {output_dir}")
    print(
        metrics[metrics["split"] == "test"][
            ["feature_set", "model", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    app()
