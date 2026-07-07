from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer

app = typer.Typer()

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "raw" / "brienz_collapse_window" / "data" / "input" / "input_pixelate"
PUBLISHED_DIR = ROOT / "data" / "raw" / "albula_rhonegletscher" / "data"
METRICS_DIR = ROOT / "reports" / "metrics"
TABLES_DIR = ROOT / "reports" / "tables"

TIMESTAMP_RE = re.compile(r"(?P<stamp>\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2}\.\d+)\.h5$")
PREDICTION_START = datetime(2023, 5, 16, 12, 50, 0)
PREDICTION_STRIDE_SECONDS = 20.48
C2_THRESHOLD = 0.75


def _parse_input_timestamp(path: Path) -> datetime:
    match = TIMESTAMP_RE.search(path.name)
    if not match:
        raise ValueError(f"Could not parse timestamp from {path.name}")
    return datetime.strptime(match.group("stamp"), "%Y-%m-%d %H-%M-%S.%f")


def _file_metrics(path: Path) -> dict[str, object]:
    start = _parse_input_timestamp(path)
    with h5py.File(path, "r") as handle:
        data = handle["csd_phase_pixelated"]
        shape = tuple(int(x) for x in data.shape)
        arr = data[:].astype(np.float32)
    absdev = np.abs(arr - 127.5)
    return {
        "path": str(path.relative_to(ROOT)),
        "filename": path.name,
        "start_time": start.isoformat(),
        "date": start.date().isoformat(),
        "dataset": "csd_phase_pixelated",
        "shape": "x".join(str(x) for x in shape),
        "frames": shape[0],
        "channels": shape[1],
        "height": shape[2],
        "width": shape[3],
        "size_mb": path.stat().st_size / 1024**2,
        "mean_pixel": float(arr.mean()),
        "std_pixel": float(arr.std()),
        "pixel_absdev_mean": float(absdev.mean()),
        "pixel_absdev_p95": float(np.quantile(absdev, 0.95)),
        "pixel_extreme_fraction": float(((arr <= 8) | (arr >= 247)).mean()),
    }


def _input_file_summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(INPUT_DIR.glob("*.h5"))
    if not files:
        raise ValueError(f"No HDF5 files found under {INPUT_DIR}")
    file_metrics = pd.DataFrame(_file_metrics(path) for path in files)
    file_metrics["coverage_hours"] = file_metrics["frames"] * PREDICTION_STRIDE_SECONDS / 3600.0
    summed_daily = (
        file_metrics.groupby("date", as_index=False)
        .agg(
            input_files=("filename", "count"),
            input_frames=("frames", "sum"),
            summed_input_window_hours=("coverage_hours", "sum"),
            input_size_gib=("size_mb", lambda s: float(s.sum() / 1024.0)),
            mean_pixel_absdev=("pixel_absdev_mean", "mean"),
            p95_pixel_absdev=("pixel_absdev_p95", "mean"),
            extreme_pixel_fraction=("pixel_extreme_fraction", "mean"),
        )
        .sort_values("date")
    )
    clipped_daily = _clipped_daily_coverage(file_metrics)
    daily = summed_daily.merge(clipped_daily, on="date", how="left")
    return file_metrics, daily


def _clipped_daily_coverage(file_metrics: pd.DataFrame) -> pd.DataFrame:
    intervals = []
    for row in file_metrics.itertuples(index=False):
        start = datetime.fromisoformat(row.start_time)
        end = start + timedelta(seconds=int(row.frames) * PREDICTION_STRIDE_SECONDS)
        intervals.append((start, end))
    if not intervals:
        return pd.DataFrame(columns=["date", "input_coverage_hours"])

    start_day = min(start.date() for start, _ in intervals)
    end_day = max(end.date() for _, end in intervals)
    days = pd.date_range(start_day, end_day, freq="D")
    rows = []
    for day in days:
        day_start = datetime.combine(day.date(), datetime.min.time())
        day_end = day_start + timedelta(days=1)
        clipped = []
        for start, end in intervals:
            left = max(start, day_start)
            right = min(end, day_end)
            if left < right:
                clipped.append((left, right))
        clipped.sort()
        merged: list[list[datetime]] = []
        for left, right in clipped:
            if not merged or left > merged[-1][1]:
                merged.append([left, right])
            else:
                merged[-1][1] = max(merged[-1][1], right)
        coverage_hours = sum((right - left).total_seconds() for left, right in merged) / 3600.0
        rows.append({"date": day.date().isoformat(), "input_coverage_hours": coverage_hours})
    return pd.DataFrame(rows)


def _published_detection_summary() -> pd.DataFrame:
    result_prob = np.load(PUBLISHED_DIR / "output" / "classification_results" / "result_prob.npy")
    result_class = np.load(PUBLISHED_DIR / "output" / "classification_results" / "result_class.npy")
    times = [PREDICTION_START + timedelta(seconds=i * PREDICTION_STRIDE_SECONDS) for i in range(len(result_class))]
    predictions = pd.DataFrame(
        {
            "time": pd.to_datetime(times),
            "date": [t.date().isoformat() for t in times],
            "predicted_class": result_class.astype(int),
            "c2_probability": result_prob[:, 2],
        }
    )
    predictions = predictions[predictions["date"].isin(["2023-06-14", "2023-06-15", "2023-06-16"])]
    return (
        predictions.groupby("date", as_index=False)
        .agg(
            prediction_windows=("c2_probability", "size"),
            c2_class_windows=("predicted_class", lambda s: int((s == 2).sum())),
            c2_threshold_windows=("c2_probability", lambda s: int((s >= C2_THRESHOLD).sum())),
            c2_probability_mean=("c2_probability", "mean"),
            c2_probability_p95=("c2_probability", lambda s: float(np.quantile(s, 0.95))),
            c2_probability_max=("c2_probability", "max"),
        )
        .assign(
            c2_threshold_hours=lambda df: df["c2_threshold_windows"] * PREDICTION_STRIDE_SECONDS / 3600.0,
            c2_class_hours=lambda df: df["c2_class_windows"] * PREDICTION_STRIDE_SECONDS / 3600.0,
        )
        .sort_values("date")
    )


def _radar_summary() -> pd.DataFrame:
    radar_path = PUBLISHED_DIR / "input" / "radar" / "rocyx_brinzauls_611_247_20230516_20230629.csv"
    radar = pd.read_csv(radar_path)
    radar["start_time"] = pd.to_datetime(radar["start_time"], utc=True)
    radar["date"] = radar["start_time"].dt.date.astype(str)
    radar = radar[radar["date"].isin(["2023-06-14", "2023-06-15", "2023-06-16"])]
    return (
        radar.groupby("date", as_index=False)
        .agg(
            radar_events=("id", "count"),
            median_radar_size=("size_category", "median"),
            max_radar_size=("size_category", "max"),
        )
        .sort_values("date")
    )


def _stalta_summary() -> pd.DataFrame:
    stalta_path = PUBLISHED_DIR / "output" / "classification_results" / "stalta_detection.csv"
    stalta = pd.read_csv(stalta_path)
    stalta["date"] = stalta["date"].astype(str)
    stalta = stalta[stalta["date"].isin(["2023-06-14", "2023-06-15", "2023-06-16"])]
    return (
        stalta.groupby("date", as_index=False)
        .agg(
            stalta_events=("start_time", "count"),
            stalta_duration_min=("duration", lambda s: float(s.sum() / 60.0)),
            max_stalta_epgv=("ePGV", "max"),
        )
        .sort_values("date")
    )


def _fmt(value: object, decimals: int = 2) -> str:
    if pd.isna(value):
        return "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{decimals}f}"
    return str(value)


@app.command()
def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    file_metrics, input_daily = _input_file_summary()
    detector_daily = _published_detection_summary()
    radar_daily = _radar_summary()
    stalta_daily = _stalta_summary()

    daily = input_daily.merge(detector_daily, on="date", how="outer")
    daily = daily.merge(radar_daily, on="date", how="outer")
    daily = daily.merge(stalta_daily, on="date", how="outer")
    daily = daily.sort_values("date")

    for column in [
        "input_files",
        "input_frames",
        "prediction_windows",
        "c2_class_windows",
        "c2_threshold_windows",
        "radar_events",
        "stalta_events",
    ]:
        if column in daily:
            daily[column] = daily[column].fillna(0).astype(int)
    for column in daily.columns:
        if column != "date" and daily[column].dtype.kind in "fc":
            daily[column] = daily[column].fillna(0.0)

    file_metrics_output = METRICS_DIR / "brienz_collapse_window_file_metrics.csv"
    daily_output = METRICS_DIR / "brienz_collapse_window_daily_summary.csv"
    table_output = TABLES_DIR / "table_34_brienz_collapse_window_audit.csv"
    summary_output = METRICS_DIR / "brienz_collapse_window_summary.json"

    file_metrics.to_csv(file_metrics_output, index=False)
    daily.to_csv(daily_output, index=False)

    table = pd.DataFrame(
        {
            "Date": daily["date"],
            "Input files": daily["input_files"].map(str),
            "Input coverage (h)": daily["input_coverage_hours"].map(lambda x: _fmt(x, 2)),
            "C2 >= 0.75 (h)": daily["c2_threshold_hours"].map(lambda x: _fmt(x, 2)),
            "C2 p95": daily["c2_probability_p95"].map(lambda x: _fmt(x, 3)),
            "Radar events": daily["radar_events"].map(str),
            "STA/LTA events": daily["stalta_events"].map(str),
        }
    )
    table.to_csv(table_output, index=False)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(INPUT_DIR.relative_to(ROOT)),
        "n_input_h5": int(len(file_metrics)),
        "total_size_bytes": int(sum((INPUT_DIR / name).stat().st_size for name in file_metrics["filename"])),
        "total_size_gib": float(file_metrics["size_mb"].sum() / 1024.0),
        "time_start": str(file_metrics["start_time"].min()),
        "time_end": str(file_metrics["start_time"].max()),
        "hdf5_dataset": "csd_phase_pixelated",
        "shape": str(file_metrics["shape"].iloc[0]),
        "prediction_stride_seconds": PREDICTION_STRIDE_SECONDS,
        "c2_threshold": C2_THRESHOLD,
        "outputs": {
            "file_metrics": str(file_metrics_output.relative_to(ROOT)),
            "daily_summary": str(daily_output.relative_to(ROOT)),
            "table": str(table_output.relative_to(ROOT)),
        },
        "claim_boundary": (
            "This is a Brienz collapse-window acquisition and detector-output audit. "
            "It supports external DAS mass-movement context but is not direct Hollin Hill "
            "operational DAS-only landslide prediction validation."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
