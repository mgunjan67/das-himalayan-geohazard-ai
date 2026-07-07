from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import torch
import typer

from das_geohazard.labeling import encode_labels
from das_geohazard.train_dl import train_small_cnn

app = typer.Typer()


@app.command()
def main(
    input: Path = typer.Option(Path("data/interim/windows.npz"), "--input"),
    output: Path = typer.Option(Path("models/checkpoints/best_dl_model.pt"), "--output"),
    metrics: Path = typer.Option(Path("reports/metrics/deep_learning_metrics.json"), "--metrics"),
    epochs: int = typer.Option(3, "--epochs"),
) -> None:
    payload = np.load(input, allow_pickle=True)
    labels, classes = encode_labels(payload["labels"])
    result = train_small_cnn(payload["windows"], labels, epochs=epochs)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": result.model.state_dict(), "classes": classes}, output)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(json.dumps({"classes": classes, "history": result.history}, indent=2), encoding="utf-8")
    print(f"Wrote checkpoint to {output}")


if __name__ == "__main__":
    app()
