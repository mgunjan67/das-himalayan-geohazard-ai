"""Utilities for the Hollin Hill landslide DAS dataset."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from .config import project_root

DATA_VAR = "__xarray_dataarray_variable__"
SECTION_IDS = tuple(range(1, 7))


@dataclass
class HollinHillSectionSummary:
    section: int
    kind: str
    path: str
    n_time: int
    n_channels: int
    start_time: str
    end_time: str
    sample_interval_seconds: float
    channel_start: int
    channel_end: int
    units: str


def resolve_hollin_path(path: str | Path = "data/raw/hollin_hill") -> Path:
    raw_dir = Path(path)
    return raw_dir if raw_dir.is_absolute() else project_root() / raw_dir


def section_file(
    section: int,
    kind: Literal["srate", "strain"] = "srate",
    raw_dir: str | Path = "data/raw/hollin_hill",
) -> Path:
    if section not in SECTION_IDS:
        raise ValueError(f"section must be one of {SECTION_IDS}")
    prefix = "srate" if kind == "srate" else "s"
    return resolve_hollin_path(raw_dir) / f"{prefix}{section}.nc"


def open_section(
    section: int,
    kind: Literal["srate", "strain"] = "srate",
    raw_dir: str | Path = "data/raw/hollin_hill",
) -> xr.DataArray:
    """Open one Hollin Hill cable section as a named time x channel DataArray."""

    path = section_file(section, kind=kind, raw_dir=raw_dir)
    if not path.exists():
        raise FileNotFoundError(path)
    ds = xr.open_dataset(path, engine="h5netcdf")
    name = "strain_rate" if kind == "srate" else "strain"
    da = ds[DATA_VAR].rename(name)
    da.attrs["section"] = section
    da.attrs["source_path"] = str(path)
    return da


def summarize_sections(
    raw_dir: str | Path = "data/raw/hollin_hill",
    kind: Literal["srate", "strain"] = "srate",
) -> pd.DataFrame:
    rows = []
    for section in SECTION_IDS:
        da = open_section(section, kind=kind, raw_dir=raw_dir)
        time = da["time"].values
        channels = da["channels"].values
        dt = np.diff(time[:2]).astype("timedelta64[ns]").astype(float)[0] / 1e9
        units = da.attrs.get("units", "")
        rows.append(
            asdict(
                HollinHillSectionSummary(
                    section=section,
                    kind=kind,
                    path=str(section_file(section, kind=kind, raw_dir=raw_dir)),
                    n_time=int(da.sizes["time"]),
                    n_channels=int(da.sizes["channels"]),
                    start_time=str(time[0]),
                    end_time=str(time[-1]),
                    sample_interval_seconds=float(dt),
                    channel_start=int(channels[0]),
                    channel_end=int(channels[-1]),
                    units=str(units),
                )
            )
        )
        da.close()
    return pd.DataFrame(rows)


def load_weather(raw_dir: str | Path = "data/raw/hollin_hill") -> pd.DataFrame:
    """Load the Hollin Hill weather CSV, whose first rows contain metadata."""

    path = resolve_hollin_path(raw_dir) / "HOLLN-2021-01.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    parameter_ids = rows[3][1:]
    parameter_names = rows[4][1:]
    parameter_units = rows[5][1:]
    columns = ["timestamp", *parameter_ids]
    df = pd.read_csv(path, skiprows=6, header=None, names=columns)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.attrs["parameter_names"] = dict(zip(parameter_ids, parameter_names, strict=False))
    df.attrs["parameter_units"] = dict(zip(parameter_ids, parameter_units, strict=False))
    return df


def rainfall_timeseries(raw_dir: str | Path = "data/raw/hollin_hill") -> pd.DataFrame:
    weather = load_weather(raw_dir)
    rain_col = "PRECIPITATION_LEVEL2"
    out = weather[["timestamp", rain_col]].rename(columns={rain_col: "rainfall_mm_30min"})
    out["rainfall_mm_30min"] = pd.to_numeric(out["rainfall_mm_30min"], errors="coerce")
    return out


def load_saa_lobe(
    lobe: Literal["eastern", "western"],
    raw_dir: str | Path = "data/raw/hollin_hill",
) -> pd.DataFrame:
    path = resolve_hollin_path(raw_dir) / f"SAA_{lobe}_lobe_new_2022_all.csv"
    df = pd.read_csv(path, sep="\t")
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])
    return df


def saa_movement_timeseries(raw_dir: str | Path = "data/raw/hollin_hill") -> pd.DataFrame:
    """Return per-lobe movement magnitude relative to first valid sensor positions."""

    frames = []
    for lobe in ("eastern", "western"):
        df = load_saa_lobe(lobe, raw_dir=raw_dir)
        sensor_ids = sorted({col.rsplit("_", 1)[-1] for col in df.columns if col.startswith("Sensor_X_")})
        displacement = []
        for sensor_id in sensor_ids:
            cols = [f"Sensor_X_{sensor_id}", f"Sensor_Y_{sensor_id}", f"Sensor_Z_{sensor_id}"]
            xyz = df[cols].apply(pd.to_numeric, errors="coerce")
            baseline = xyz.dropna().head(1)
            if baseline.empty:
                continue
            delta = xyz - baseline.iloc[0]
            mag = np.sqrt(np.square(delta).sum(axis=1))
            displacement.append(mag.to_numpy(dtype=float))
        if displacement:
            arr = np.vstack(displacement).T
            max_disp = np.nanmax(arr, axis=1)
            mean_disp = np.nanmean(arr, axis=1)
            n_valid = np.isfinite(arr).sum(axis=1)
        else:
            max_disp = np.full(len(df), np.nan)
            mean_disp = np.full(len(df), np.nan)
            n_valid = np.zeros(len(df), dtype=int)
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": df["TIMESTAMP"],
                    "lobe": lobe,
                    "max_displacement": max_disp,
                    "mean_displacement": mean_disp,
                    "n_valid_sensors": n_valid,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def saa_relative_movement_between(
    start_time: str | pd.Timestamp,
    end_time: str | pd.Timestamp,
    raw_dir: str | Path = "data/raw/hollin_hill",
) -> pd.DataFrame:
    """Compute SAA movement relative to the first valid sample inside an interval."""

    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)
    frames = []
    for lobe in ("eastern", "western"):
        df = load_saa_lobe(lobe, raw_dir=raw_dir)
        df = df[(df["TIMESTAMP"] >= start) & (df["TIMESTAMP"] <= end)].copy()
        sensor_ids = sorted({col.rsplit("_", 1)[-1] for col in df.columns if col.startswith("Sensor_X_")})
        displacement = []
        for sensor_id in sensor_ids:
            cols = [f"Sensor_X_{sensor_id}", f"Sensor_Y_{sensor_id}", f"Sensor_Z_{sensor_id}"]
            xyz = df[cols].apply(pd.to_numeric, errors="coerce")
            baseline = xyz.dropna().head(1)
            if baseline.empty:
                continue
            delta = xyz - baseline.iloc[0]
            displacement.append(np.sqrt(np.square(delta).sum(axis=1)).to_numpy(dtype=float))
        if displacement:
            arr = np.vstack(displacement).T
            max_disp = np.nanmax(arr, axis=1)
            mean_disp = np.nanmean(arr, axis=1)
            n_valid = np.isfinite(arr).sum(axis=1)
        else:
            max_disp = np.full(len(df), np.nan)
            mean_disp = np.full(len(df), np.nan)
            n_valid = np.zeros(len(df), dtype=int)
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": df["TIMESTAMP"],
                    "lobe": lobe,
                    "relative_max_displacement": max_disp,
                    "relative_mean_displacement": mean_disp,
                    "n_valid_sensors": n_valid,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def saa_sensor_velocity_between(
    start_time: str | pd.Timestamp,
    end_time: str | pd.Timestamp,
    raw_dir: str | Path = "data/raw/hollin_hill",
) -> pd.DataFrame:
    """Compute vector velocity per fixed, complete ShapeArray sensor before aggregation."""

    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)
    frames: list[pd.DataFrame] = []
    for lobe in ("eastern", "western"):
        df = load_saa_lobe(lobe, raw_dir=raw_dir)
        df = df[(df["TIMESTAMP"] >= start) & (df["TIMESTAMP"] <= end)].copy()
        timestamps = pd.to_datetime(df["TIMESTAMP"])
        seconds = timestamps.diff().dt.total_seconds().to_numpy(float)
        sensor_ids = sorted({col.rsplit("_", 1)[-1] for col in df.columns if col.startswith("Sensor_X_")})
        for sensor_id in sensor_ids:
            cols = [f"Sensor_X_{sensor_id}", f"Sensor_Y_{sensor_id}", f"Sensor_Z_{sensor_id}"]
            xyz = df[cols].apply(pd.to_numeric, errors="coerce")
            if xyz.isna().any().any():
                continue
            delta = xyz.diff().to_numpy(float)
            velocity = delta / seconds[:, None]
            speed = np.sqrt(np.square(velocity).sum(axis=1))
            frames.append(
                pd.DataFrame(
                    {
                        "timestamp": timestamps,
                        "lobe": lobe,
                        "sensor_id": str(sensor_id),
                        "velocity_x_m_per_s": velocity[:, 0],
                        "velocity_y_m_per_s": velocity[:, 1],
                        "velocity_z_m_per_s": velocity[:, 2],
                        "speed_m_per_s": speed,
                        "fixed_complete_sensor_set": True,
                    }
                )
            )
    if not frames:
        raise ValueError("No complete ShapeArray sensors are available in the requested interval.")
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "lobe", "sensor_id"])


def write_metadata(
    output: str | Path,
    raw_dir: str | Path = "data/raw/hollin_hill",
) -> None:
    raw_path = resolve_hollin_path(raw_dir)
    section_summary = summarize_sections(raw_dir=raw_path, kind="srate")
    rainfall = rainfall_timeseries(raw_dir=raw_path)
    saa = saa_movement_timeseries(raw_dir=raw_path)
    payload = {
        "dataset": "Hollin Hill landslide DAS",
        "raw_dir": str(raw_path),
        "n_srate_sections": len(section_summary),
        "total_srate_channels": int(section_summary["n_channels"].sum()),
        "start_time": str(section_summary["start_time"].min()),
        "end_time": str(section_summary["end_time"].max()),
        "sample_interval_seconds": float(section_summary["sample_interval_seconds"].median()),
        "rainfall_rows": int(len(rainfall)),
        "saa_rows": int(len(saa)),
        "notes": [
            "srate*.nc files are strain-rate products used as the primary DAS input.",
            "SAA movement is computed from Sensor_X/Y/Z displacement relative to first valid sensor positions.",
            "This metadata is for local reproducibility; cite the original Zenodo dataset and Nature Communications paper.",
        ],
    }
    output_path = Path(output)
    if not output_path.is_absolute():
        output_path = project_root() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
