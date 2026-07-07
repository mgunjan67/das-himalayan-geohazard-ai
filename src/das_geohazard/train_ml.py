"""Train classical ML baselines from DAS feature tables."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import typer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import project_root
from .evaluate import classification_metrics
from .models_ml import classifier_factories
from .utils import set_random_seed, write_json

app = typer.Typer(help="Train classical DAS ML baselines.")


def train_from_feature_table(
    feature_csv: str | Path = "data/interim/features.csv",
    model_output: str | Path = "models/checkpoints/best_ml_model.joblib",
    metrics_output: str | Path = "reports/metrics/ml_baseline_metrics.json",
    random_seed: int = 42,
) -> dict:
    set_random_seed(random_seed)
    feature_path = Path(feature_csv)
    if not feature_path.is_absolute():
        feature_path = project_root() / feature_path
    df = pd.read_csv(feature_path)
    if "label" not in df:
        raise ValueError("Feature table must contain a 'label' column.")
    y_raw = df["label"].astype(str)
    x = df.drop(columns=[c for c in ["label", "window_id"] if c in df]).select_dtypes(include=["number"])
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    split = int(round(len(df) * 0.8))
    if split <= 0 or split >= len(df) or len(set(y[:split])) < 2:
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=random_seed, stratify=y if len(set(y)) > 1 else None)
    else:
        x_train, x_test, y_train, y_test = x.iloc[:split], x.iloc[split:], y[:split], y[split:]

    best_name = ""
    best_score = -1.0
    best_model = None
    all_metrics = {}
    for name, estimator in classifier_factories(random_seed).items():
        model = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", estimator)])
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        metrics = classification_metrics(y_test, pred, labels=list(encoder.classes_))
        all_metrics[name] = metrics
        if metrics["balanced_accuracy"] > best_score:
            best_name = name
            best_score = metrics["balanced_accuracy"]
            best_model = model

    output = Path(model_output)
    if not output.is_absolute():
        output = project_root() / output
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "label_encoder": encoder, "feature_columns": list(x.columns), "model_name": best_name}, output)

    metrics_payload = {"best_model": best_name, "best_balanced_accuracy": best_score, "models": all_metrics}
    metrics_path = Path(metrics_output)
    if not metrics_path.is_absolute():
        metrics_path = project_root() / metrics_path
    write_json(metrics_path, metrics_payload)
    return metrics_payload


@app.command()
def main(
    features: Path = typer.Option(Path("data/interim/features.csv"), "--features"),
    output: Path = typer.Option(Path("models/checkpoints/best_ml_model.joblib"), "--output"),
) -> None:
    metrics = train_from_feature_table(features, output)
    typer.echo(f"Best ML model: {metrics['best_model']} balanced_accuracy={metrics['best_balanced_accuracy']:.3f}")


if __name__ == "__main__":
    app()
