from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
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
import typer

app = typer.Typer()


MODEL_COLUMNS = {
    "ml_das_only_logistic_regression": ("ml", "das_only", "logistic_regression"),
    "ml_das_rain_logistic_regression": ("ml", "das_rain", "logistic_regression"),
    "ml_das_rain_hist_gradient_boosting": ("ml", "das_rain", "hist_gradient_boosting"),
    "dl_compact_cnn": ("dl", "das_tensor", "compact_cnn"),
    "dl_residual_cnn": ("dl", "das_tensor", "residual_cnn"),
    "dl_hybrid_cnn_rain": ("dl", "das_tensor_rain", "hybrid_cnn_rain"),
    "seq_cnn_gru": ("sequence", "das_sequence", "sequence_cnn_gru"),
    "seq_cnn_gru_rain": ("sequence", "das_sequence_rain", "sequence_cnn_gru_rain"),
}

ENSEMBLES = {
    "das_only_equal_average": [
        "ml_das_only_logistic_regression",
        "dl_compact_cnn",
        "dl_residual_cnn",
        "seq_cnn_gru",
    ],
    "rain_equal_average": [
        "ml_das_rain_logistic_regression",
        "dl_hybrid_cnn_rain",
        "seq_cnn_gru_rain",
    ],
    "rain_stacked_logistic": [
        "ml_das_rain_logistic_regression",
        "ml_das_rain_hist_gradient_boosting",
        "dl_hybrid_cnn_rain",
        "seq_cnn_gru_rain",
    ],
    "all_stacked_logistic": [
        "ml_das_only_logistic_regression",
        "ml_das_rain_logistic_regression",
        "dl_compact_cnn",
        "dl_residual_cnn",
        "dl_hybrid_cnn_rain",
        "seq_cnn_gru",
        "seq_cnn_gru_rain",
    ],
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


def _load_predictions(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["window_start", "window_end"])
    df = df.copy()
    df["source"] = source
    df["model_key"] = (
        source
        + "_"
        + df["feature_set"].astype(str)
        + "_"
        + df["model"].astype(str)
    )
    return df


def _model_frame(df: pd.DataFrame, source: str, feature_set: str, model: str, key: str) -> pd.DataFrame:
    subset = df[
        (df["source"] == source)
        & (df["feature_set"] == feature_set)
        & (df["model"] == model)
    ].copy()
    if subset.empty:
        raise ValueError(f"No predictions found for {source}/{feature_set}/{model}")
    subset = (
        subset.groupby(["split", "window_end"], as_index=False)
        .agg(
            probability=("probability", "max"),
            window_start=("window_start", "first"),
            phase=("phase", "first"),
            target=("target", "max"),
            rain_6h_mm=("rain_6h_mm", "max"),
            saa_relative_max_displacement_eastern=("saa_relative_max_displacement_eastern", "max"),
            saa_relative_max_displacement_western=("saa_relative_max_displacement_western", "max"),
        )
        .rename(columns={"probability": key})
    )
    return subset


def _build_matrix(predictions: pd.DataFrame) -> pd.DataFrame:
    frames: list[tuple[str, pd.DataFrame]] = []
    for key, (source, feature_set, model) in MODEL_COLUMNS.items():
        frames.append((key, _model_frame(predictions, source, feature_set, model, key)))
    first_key, merged = frames[0]
    if first_key not in merged.columns:
        raise ValueError(f"Missing expected probability column: {first_key}")
    for key, frame in frames[1:]:
        merged = merged.merge(
            frame[["split", "window_end", key]],
            on=["split", "window_end"],
            how="inner",
        )
    if merged.empty:
        raise ValueError("No common timestamps found across selected model predictions.")
    return merged.sort_values(["split", "window_end"]).reset_index(drop=True)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def _equal_average(matrix: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return matrix[columns].to_numpy(dtype=float).mean(axis=1)


def _fit_stack(train: pd.DataFrame, columns: list[str]) -> LogisticRegression:
    x_train = _logit(train[columns].to_numpy(dtype=float))
    y_train = train["target"].to_numpy(dtype=int)
    return LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000).fit(x_train, y_train)


@app.command()
def main(
    ml_predictions: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ml_predictions.csv"),
        "--ml-predictions",
    ),
    dl_predictions: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_predictions.csv"),
        "--dl-predictions",
    ),
    sequence_predictions: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_predictions.csv"),
        "--sequence-predictions",
    ),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ensemble_metrics.csv"),
        "--metrics-output",
    ),
    predictions_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ensemble_predictions.csv"),
        "--predictions-output",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ensemble_summary.json"),
        "--summary-output",
    ),
    validation_split: str = typer.Option("validation", "--validation-split"),
    test_split: str = typer.Option("test", "--test-split"),
) -> None:
    predictions = pd.concat(
        [
            _load_predictions(ml_predictions, "ml"),
            _load_predictions(dl_predictions, "dl"),
            _load_predictions(sequence_predictions, "sequence"),
        ],
        ignore_index=True,
    )
    matrix = _build_matrix(predictions)
    validation = matrix[matrix["split"] == validation_split].copy()
    test = matrix[matrix["split"] == test_split].copy()
    if validation.empty or test.empty:
        raise ValueError("Validation and test splits are both required for ensemble fitting.")

    stackers: dict[str, LogisticRegression] = {}
    rows = []
    prediction_frames = []
    ensemble_details: dict[str, object] = {}
    for model_name, columns in ENSEMBLES.items():
        if "stacked" in model_name:
            stacker = _fit_stack(validation, columns)
            stackers[model_name] = stacker
            ensemble_details[model_name] = {
                "columns": columns,
                "intercept": stacker.intercept_.tolist(),
                "coefficients": stacker.coef_.tolist(),
                "note": "Meta-learner fit on validation section only; test split remains held out.",
            }
        else:
            ensemble_details[model_name] = {"columns": columns, "weights": [1.0 / len(columns)] * len(columns)}

        for split_name, split_matrix in [(validation_split, validation), (test_split, test)]:
            if "stacked" in model_name:
                prob = stackers[model_name].predict_proba(
                    _logit(split_matrix[columns].to_numpy(dtype=float))
                )[:, 1]
            else:
                prob = _equal_average(split_matrix, columns)
            y = split_matrix["target"].to_numpy(dtype=int)
            rows.append(
                {
                    "feature_set": "ensemble",
                    "model": model_name,
                    "split": split_name,
                    "n_rows": int(len(split_matrix)),
                    "positive_fraction": float(y.mean()),
                    "components": "|".join(columns),
                    **_metrics(y, prob),
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "section": np.where(split_name == validation_split, 5, 6),
                        "window_start": split_matrix["window_start"].values,
                        "window_end": split_matrix["window_end"].values,
                        "phase": split_matrix["phase"].values,
                        "target": y,
                        "rain_6h_mm": split_matrix["rain_6h_mm"].values,
                        "saa_relative_max_displacement_eastern": split_matrix[
                            "saa_relative_max_displacement_eastern"
                        ].values,
                        "saa_relative_max_displacement_western": split_matrix[
                            "saa_relative_max_displacement_western"
                        ].values,
                        "feature_set": "ensemble",
                        "model": model_name,
                        "split": split_name,
                        "probability": prob,
                    }
                )
            )

    metrics = pd.DataFrame(rows).sort_values(
        ["split", "average_precision", "f1"], ascending=[True, False, False]
    )
    output_predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_output, index=False)
    output_predictions.to_csv(predictions_output, index=False)
    summary = {
        "matrix_rows": int(len(matrix)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "model_columns": MODEL_COLUMNS,
        "ensembles": ensemble_details,
        "caveat": (
            "Ensembles are fit or selected using the validation section and evaluated "
            "on the held-out test section. This remains a single-event benchmark."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote ensemble metrics: {metrics_output}")
    print(f"Wrote ensemble predictions: {predictions_output}")
    print(f"Wrote ensemble summary: {summary_output}")
    print(
        metrics[metrics["split"] == test_split][
            [
                "feature_set",
                "model",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    app()
