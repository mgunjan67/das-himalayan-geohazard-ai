from __future__ import annotations

from pathlib import Path

import numpy as np
import typer

from das_geohazard.data_io import load_das
from das_geohazard.windows import make_windows

app = typer.Typer()


@app.command()
def main(
    input: Path = typer.Option(Path("data/raw/synthetic/synthetic_das.h5"), "--input"),
    output: Path = typer.Option(Path("data/interim/windows.npz"), "--output"),
    window_seconds: float = typer.Option(2.0, "--window-seconds"),
    overlap: float = typer.Option(0.5, "--overlap"),
) -> None:
    record = load_das(input)
    windowed = make_windows(record.data, record.fs, window_seconds, overlap, labels=record.labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, windows=windowed.windows, starts=windowed.starts, labels=windowed.labels, fs=record.fs)
    print(f"Wrote {len(windowed.windows)} windows to {output}")


if __name__ == "__main__":
    app()
