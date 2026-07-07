from __future__ import annotations

from pathlib import Path

import numpy as np
import typer

from das_geohazard.features import extract_feature_table

app = typer.Typer()


@app.command()
def main(
    input: Path = typer.Option(Path("data/interim/windows.npz"), "--input"),
    output: Path = typer.Option(Path("data/interim/features.csv"), "--output"),
) -> None:
    payload = np.load(input, allow_pickle=True)
    labels = payload["labels"] if "labels" in payload and payload["labels"].shape else None
    df = extract_feature_table(payload["windows"], float(payload["fs"]), labels=labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Wrote feature table to {output}")


if __name__ == "__main__":
    app()
