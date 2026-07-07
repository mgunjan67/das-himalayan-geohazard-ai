from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer

app = typer.Typer()

FILENAME_RE = re.compile(
    r"(?P<site>[A-Za-z]+)_(?P<fs_hz>\d+)Hz_(?P<dx_m>\d+)m_(?P<date>\d{8})_(?P<time>\d{6})\.(?P<millis>\d+)\.h5$"
)


def _parse_start_time(path: Path) -> str:
    match = FILENAME_RE.match(path.name)
    if not match:
        return ""
    groups = match.groupdict()
    return datetime.strptime(
        f"{groups['date']} {groups['time']}.{groups['millis']}",
        "%Y%m%d %H%M%S.%f",
    ).isoformat()


def _robust_scale(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    center = float(np.median(finite))
    scale = float(np.median(np.abs(finite - center)) * 1.4826)
    return center, max(scale, 1e-8)


def _resample_window(arr: np.ndarray, time_samples: int, channel_samples: int) -> np.ndarray:
    time_idx = np.linspace(0, arr.shape[0] - 1, time_samples).round().astype(int)
    channel_idx = np.linspace(0, arr.shape[1] - 1, channel_samples).round().astype(int)
    return arr[np.ix_(time_idx, channel_idx)]


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/albula_rhonegletscher"), "--raw-dir"),
    output: Path = typer.Option(
        Path("data/processed/brienz_envidat/raw_waterfall_tensors_300s.npz"),
        "--output",
    ),
    metadata_output: Path = typer.Option(
        Path("data/processed/brienz_envidat/raw_waterfall_tensors_300s_metadata.csv"),
        "--metadata-output",
    ),
    summary_output: Path = typer.Option(
        Path("data/processed/brienz_envidat/raw_waterfall_tensors_300s_summary.json"),
        "--summary-output",
    ),
    time_samples: int = typer.Option(96, "--time-samples", min=16),
    channel_samples: int = typer.Option(96, "--channel-samples", min=16),
    channel_stride: int = typer.Option(64, "--channel-stride", min=1),
    clip_value: float = typer.Option(8.0, "--clip-value", min=1.0),
    max_files: int | None = typer.Option(None, "--max-files", min=1),
) -> None:
    files = sorted(raw_dir.glob("data/raw_data/**/*.h5"))
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No Brienz raw HDF5 files found under {raw_dir / 'data/raw_data'}")

    tensors: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    for file_idx, path in enumerate(files):
        with h5py.File(path, "r") as handle:
            traces = handle["Traces"][:].astype("float32", copy=False)
        traces = np.nan_to_num(traces, nan=0.0, posinf=0.0, neginf=0.0)
        center, scale = _robust_scale(traces)
        n_channels = traces.shape[1]
        if n_channels < channel_samples:
            starts = [0]
        else:
            starts = list(range(0, n_channels - channel_samples + 1, channel_stride))
            final_start = n_channels - channel_samples
            if starts[-1] != final_start:
                starts.append(final_start)
        for crop_idx, start in enumerate(starts):
            crop = traces[:, start : start + channel_samples]
            if crop.shape[1] != channel_samples:
                crop = _resample_window(traces, time_samples=traces.shape[0], channel_samples=channel_samples)
            tensor = _resample_window(crop, time_samples=time_samples, channel_samples=channel_samples)
            tensor = np.clip((tensor - center) / scale, -clip_value, clip_value).astype("float16")
            tensors.append(tensor)
            rows.append(
                {
                    "source_file": str(path),
                    "filename": path.name,
                    "file_index": file_idx,
                    "crop_index": crop_idx,
                    "channel_start": int(start),
                    "channel_end": int(start + channel_samples - 1),
                    "start_time": _parse_start_time(path),
                    "center": center,
                    "scale": scale,
                }
            )
        print(f"Prepared {path.name}: {len(starts)} channel crops")

    x = np.stack(tensors, axis=0)
    metadata = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        x=x,
        source_file=metadata["source_file"].to_numpy(dtype=object),
        start_time=metadata["start_time"].to_numpy(dtype=object),
        channel_start=metadata["channel_start"].to_numpy(dtype=np.int64),
        channel_end=metadata["channel_end"].to_numpy(dtype=np.int64),
    )
    metadata.to_csv(metadata_output, index=False)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "Brienz EnviDat raw DAS waterfall tensors",
        "source_raw_dir": str(raw_dir),
        "n_source_files": int(len(files)),
        "n_tensors": int(len(x)),
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "time_samples": int(time_samples),
        "channel_samples": int(channel_samples),
        "channel_stride": int(channel_stride),
        "clip_value": float(clip_value),
        "role": "External unlabeled DAS tensors for Brienz-to-Hollin self-supervised encoder pretraining.",
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote Brienz tensor dataset: {output} shape={x.shape} dtype={x.dtype}")
    print(f"Wrote metadata: {metadata_output}")
    print(f"Wrote summary: {summary_output}")


if __name__ == "__main__":
    app()
