from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import h5py
import pandas as pd
import typer

app = typer.Typer()

FILENAME_RE = re.compile(
    r"(?P<site>[A-Za-z]+)_(?P<fs_hz>\d+)Hz_(?P<dx_m>\d+)m_(?P<date>\d{8})_(?P<time>\d{6})\.(?P<millis>\d+)\.h5$"
)


def _parse_filename(path: Path) -> dict[str, object]:
    match = FILENAME_RE.match(path.name)
    if not match:
        return {
            "site": "unknown",
            "sampling_rate_hz": None,
            "channel_spacing_m": None,
            "start_time": None,
        }
    groups = match.groupdict()
    start = datetime.strptime(
        f"{groups['date']} {groups['time']}.{groups['millis']}",
        "%Y%m%d %H%M%S.%f",
    )
    return {
        "site": groups["site"],
        "sampling_rate_hz": float(groups["fs_hz"]),
        "channel_spacing_m": float(groups["dx_m"]),
        "start_time": start.isoformat(),
    }


def _inspect_h5(path: Path) -> dict[str, object]:
    with h5py.File(path, "r") as handle:
        traces = handle["Traces"]
        distance = handle["Distance"]
        return {
            "traces_shape": "x".join(str(x) for x in traces.shape),
            "time_samples": int(traces.shape[0]),
            "channels": int(traces.shape[1]),
            "traces_dtype": str(traces.dtype),
            "distance_shape": "x".join(str(x) for x in distance.shape),
            "distance_dtype": str(distance.dtype),
        }


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/albula_rhonegletscher"), "--raw-dir"),
    output: Path = typer.Option(Path("data/processed/brienz_envidat/file_catalog.csv"), "--output"),
    summary_output: Path = typer.Option(
        Path("data/processed/brienz_envidat/brienz_envidat_summary.json"),
        "--summary-output",
    ),
) -> None:
    files = sorted(raw_dir.glob("data/raw_data/**/*.h5"))
    if not files:
        raise ValueError(f"No HDF5 files found under {raw_dir / 'data/raw_data'}")

    rows = []
    for path in files:
        parsed = _parse_filename(path)
        inspected = _inspect_h5(path)
        sampling_rate = parsed["sampling_rate_hz"] or 0.0
        duration_seconds = inspected["time_samples"] / sampling_rate if sampling_rate else None
        rows.append(
            {
                "path": str(path),
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "size_mb": path.stat().st_size / 1024**2,
                "dataset_id_inferred": "envidat.541",
                **parsed,
                **inspected,
                "duration_seconds": duration_seconds,
            }
        )

    catalog = pd.DataFrame(rows).sort_values("start_time")
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output, index=False)
    start = pd.to_datetime(catalog["start_time"]).min()
    end = pd.to_datetime(catalog["start_time"]).max() + pd.to_timedelta(
        catalog["duration_seconds"].iloc[-1],
        unit="s",
    )
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_identity_inferred": "Brienz EnviDat DAS paths from envidat.541",
        "storage_folder": str(raw_dir),
        "n_h5_files": int(len(catalog)),
        "total_size_gb": float(catalog["size_bytes"].sum() / 1024**3),
        "start_time": start.isoformat(),
        "end_time": end.isoformat(),
        "duration_hours": float((end - start).total_seconds() / 3600.0),
        "sampling_rate_hz": float(catalog["sampling_rate_hz"].dropna().iloc[0]),
        "channel_spacing_m": float(catalog["channel_spacing_m"].dropna().iloc[0]),
        "channels": int(catalog["channels"].iloc[0]),
        "time_samples_per_file": int(catalog["time_samples"].iloc[0]),
        "traces_dataset": "/Traces",
        "distance_dataset": "/Distance",
        "warning": (
            "The provided URL list is Brienz-named, not Albula/Rhonegletscher-named. "
            "Do not cite or use it as Albula/Rhonegletscher without external metadata confirmation."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote Brienz file catalog: {output}")
    print(f"Wrote Brienz summary: {summary_output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
