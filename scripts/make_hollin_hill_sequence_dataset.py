from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer

app = typer.Typer()


def _as_datetime(values: np.ndarray) -> pd.Series:
    return pd.to_datetime(pd.Series(values.astype(str)))


@app.command()
def main(
    base_dataset: Path = typer.Option(
        Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"),
        "--base-dataset",
    ),
    output: Path = typer.Option(
        Path("data/processed/hollin_hill/sequence_windows_30min.npz"),
        "--output",
    ),
    metadata_output: Path = typer.Option(
        Path("data/processed/hollin_hill/sequence_windows_30min_metadata.csv"),
        "--metadata-output",
    ),
    summary_output: Path = typer.Option(
        Path("data/processed/hollin_hill/sequence_windows_30min_summary.json"),
        "--summary-output",
    ),
    sequence_length: int = typer.Option(6, "--sequence-length", min=2),
    expected_stride_seconds: float = typer.Option(300.0, "--expected-stride-seconds", min=1.0),
    max_gap_seconds: float = typer.Option(330.0, "--max-gap-seconds", min=1.0),
) -> None:
    payload = np.load(base_dataset, allow_pickle=True)
    required = [
        "target",
        "section",
        "window_start",
        "window_end",
        "phase",
        "rain_features",
        "rainfall_mm_30min",
        "rain_1h_mm",
        "rain_6h_mm",
        "rain_24h_mm",
        "saa_relative_max_displacement_eastern",
        "saa_relative_max_displacement_western",
    ]
    missing = [name for name in required if name not in payload.files]
    if missing:
        raise ValueError(f"Base DL dataset is missing required arrays: {missing}")

    base = pd.DataFrame(
        {
            "base_index": np.arange(len(payload["target"]), dtype=np.int64),
            "section": payload["section"].astype("int64"),
            "window_start": _as_datetime(payload["window_start"]),
            "window_end": _as_datetime(payload["window_end"]),
            "phase": payload["phase"].astype(str),
            "target": payload["target"].astype("int64"),
            "rainfall_mm_30min": payload["rainfall_mm_30min"].astype("float32"),
            "rain_1h_mm": payload["rain_1h_mm"].astype("float32"),
            "rain_6h_mm": payload["rain_6h_mm"].astype("float32"),
            "rain_24h_mm": payload["rain_24h_mm"].astype("float32"),
            "saa_relative_max_displacement_eastern": payload[
                "saa_relative_max_displacement_eastern"
            ].astype("float32"),
            "saa_relative_max_displacement_western": payload[
                "saa_relative_max_displacement_western"
            ].astype("float32"),
        }
    ).sort_values(["section", "window_end"])

    min_gap = max(1.0, expected_stride_seconds - (max_gap_seconds - expected_stride_seconds))
    sequence_indices: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    dropped_for_gaps = 0

    for section, group in base.groupby("section", sort=True):
        group = group.sort_values("window_end").reset_index(drop=True)
        if len(group) < sequence_length:
            continue
        base_indices = group["base_index"].to_numpy(dtype=np.int64)
        times = group["window_end"].to_numpy(dtype="datetime64[ns]")
        for start in range(0, len(group) - sequence_length + 1):
            stop = start + sequence_length
            seq_times = times[start:stop]
            gaps = np.diff(seq_times) / np.timedelta64(1, "s")
            if not np.all((gaps >= min_gap) & (gaps <= max_gap_seconds)):
                dropped_for_gaps += 1
                continue
            seq_base_indices = base_indices[start:stop]
            first = group.iloc[start]
            final = group.iloc[stop - 1]
            sequence_indices.append(seq_base_indices)
            rows.append(
                {
                    "sequence_id": len(rows),
                    "section": int(section),
                    "sequence_length": int(sequence_length),
                    "window_start": pd.Timestamp(first.window_start).isoformat(),
                    "window_end": pd.Timestamp(final.window_end).isoformat(),
                    "first_base_index": int(seq_base_indices[0]),
                    "last_base_index": int(seq_base_indices[-1]),
                    "phase": str(final.phase),
                    "phase_sequence": "|".join(group.iloc[start:stop]["phase"].astype(str)),
                    "target": int(final.target),
                    "positive_windows_in_sequence": int(group.iloc[start:stop]["target"].sum()),
                    "rainfall_mm_30min": float(final.rainfall_mm_30min),
                    "rain_1h_mm": float(final.rain_1h_mm),
                    "rain_6h_mm": float(final.rain_6h_mm),
                    "rain_24h_mm": float(final.rain_24h_mm),
                    "saa_relative_max_displacement_eastern": float(
                        final.saa_relative_max_displacement_eastern
                    ),
                    "saa_relative_max_displacement_western": float(
                        final.saa_relative_max_displacement_western
                    ),
                }
            )

    if not sequence_indices:
        raise ValueError("No valid temporal sequences were generated.")

    metadata = pd.DataFrame(rows)
    sequence_index_array = np.stack(sequence_indices, axis=0).astype(np.int64)
    final_indices = sequence_index_array[:, -1]
    rain_features = payload["rain_features"][final_indices].astype("float32")

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        sequence_indices=sequence_index_array,
        rain_features=rain_features,
        target=metadata["target"].to_numpy(dtype=np.int64),
        section=metadata["section"].to_numpy(dtype=np.int64),
        window_start=metadata["window_start"].to_numpy(dtype=object),
        window_end=metadata["window_end"].to_numpy(dtype=object),
        phase=metadata["phase"].to_numpy(dtype=object),
        rainfall_mm_30min=metadata["rainfall_mm_30min"].to_numpy(dtype=np.float32),
        rain_1h_mm=metadata["rain_1h_mm"].to_numpy(dtype=np.float32),
        rain_6h_mm=metadata["rain_6h_mm"].to_numpy(dtype=np.float32),
        rain_24h_mm=metadata["rain_24h_mm"].to_numpy(dtype=np.float32),
        saa_relative_max_displacement_eastern=metadata[
            "saa_relative_max_displacement_eastern"
        ].to_numpy(dtype=np.float32),
        saa_relative_max_displacement_western=metadata[
            "saa_relative_max_displacement_western"
        ].to_numpy(dtype=np.float32),
        base_dataset=np.array(str(base_dataset), dtype=object),
    )
    metadata.to_csv(metadata_output, index=False)
    summary = {
        "dataset": "Hollin Hill real DAS temporal tensor sequences",
        "base_dataset": str(base_dataset),
        "output": str(output),
        "metadata_output": str(metadata_output),
        "n_sequences": int(len(metadata)),
        "sequence_length": int(sequence_length),
        "base_window_shape": list(payload["x"].shape[1:]) if "x" in payload.files else None,
        "expected_stride_seconds": float(expected_stride_seconds),
        "max_gap_seconds": float(max_gap_seconds),
        "dropped_for_gap_mismatch": int(dropped_for_gaps),
        "sections": sorted(int(x) for x in metadata["section"].unique()),
        "target_positive_fraction": float(metadata["target"].mean()),
        "note": "Real-data sequence dataset. Tensors are referenced by index from the base DL dataset.",
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote sequence dataset: {output}")
    print(f"Wrote sequence metadata: {metadata_output}")
    print(f"Wrote sequence summary: {summary_output}")
    print(
        metadata.groupby("section")["target"]
        .agg(n_sequences="size", positive_fraction="mean")
        .to_string()
    )


if __name__ == "__main__":
    app()
