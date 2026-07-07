from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import typer

app = typer.Typer()


@app.command()
def main(
    model: Path = typer.Option(Path("models/checkpoints/best_ml_model.joblib"), "--model"),
    features: Path = typer.Option(Path("data/interim/features.csv"), "--features"),
) -> None:
    payload = joblib.load(model)
    df = pd.read_csv(features)
    x = df[payload["feature_columns"]]
    pred = payload["label_encoder"].inverse_transform(payload["model"].predict(x))
    print(pd.Series(pred).value_counts().to_string())


if __name__ == "__main__":
    app()
