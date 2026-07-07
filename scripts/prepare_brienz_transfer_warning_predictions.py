from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import typer

app = typer.Typer()


@app.command()
def main(
    transfer_predictions: Path = typer.Option(
        Path("reports/metrics/hollin_hill_brienz_transfer_predictions.csv"),
        "--transfer-predictions",
    ),
    hollin_dataset: Path = typer.Option(
        Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"),
        "--hollin-dataset",
    ),
    output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_brienz_transfer_warning_predictions.csv"),
        "--output",
    ),
) -> None:
    predictions = pd.read_csv(transfer_predictions, parse_dates=["window_start", "window_end"])
    payload = np.load(hollin_dataset, allow_pickle=True)
    metadata = pd.DataFrame(
        {
            "section": payload["section"].astype("int64"),
            "window_start": pd.to_datetime(payload["window_start"]),
            "window_end": pd.to_datetime(payload["window_end"]),
            "rain_6h_mm": payload["rain_6h_mm"].astype("float32"),
            "saa_relative_max_displacement_eastern": payload[
                "saa_relative_max_displacement_eastern"
            ].astype("float32"),
            "saa_relative_max_displacement_western": payload[
                "saa_relative_max_displacement_western"
            ].astype("float32"),
        }
    )
    enriched = predictions.merge(
        metadata,
        on=["section", "window_start", "window_end"],
        how="left",
        validate="many_to_one",
    )
    missing = int(enriched["rain_6h_mm"].isna().sum())
    if missing:
        raise ValueError(f"{missing} transfer prediction rows could not be matched to Hollin metadata.")
    enriched["feature_set"] = "das_tensor_transfer"
    enriched["model"] = enriched["model"].astype(str) + "_" + enriched["initialization"].astype(str)
    ordered = [
        "section",
        "window_start",
        "window_end",
        "phase",
        "target",
        "rain_6h_mm",
        "saa_relative_max_displacement_eastern",
        "saa_relative_max_displacement_western",
        "feature_set",
        "model",
        "split",
        "probability",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    enriched[ordered].to_csv(output, index=False)
    print(f"Wrote transfer warning predictions: {output}")
    print(enriched[["model", "split", "probability"]].groupby(["model", "split"]).size().to_string())


if __name__ == "__main__":
    app()
