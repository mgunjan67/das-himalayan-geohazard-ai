from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import typer

from das_geohazard.hollin_hill import open_section, rainfall_timeseries, saa_relative_movement_between

app = typer.Typer()


def _robust_window_features(window: np.ndarray) -> dict[str, float]:
    arr = np.asarray(window, dtype=float)
    valid_fraction = float(np.isfinite(arr).mean())
    if valid_fraction == 0.0:
        return {
            "valid_fraction": 0.0,
            "rms": np.nan,
            "mean_abs": np.nan,
            "p95_abs": np.nan,
            "p99_abs": np.nan,
            "max_abs": np.nan,
            "channel_energy_mean": np.nan,
            "channel_energy_std": np.nan,
            "channel_energy_p95": np.nan,
            "channel_mean_spread": np.nan,
            "temporal_diff_rms": np.nan,
        }
    abs_arr = np.abs(arr)
    with np.errstate(invalid="ignore"):
        channel_energy = np.sqrt(np.nanmean(np.square(arr), axis=0))
        channel_mean = np.nanmean(arr, axis=0)
    diffs = np.diff(arr, axis=0)
    return {
        "valid_fraction": valid_fraction,
        "rms": float(np.sqrt(np.nanmean(np.square(arr)))),
        "mean_abs": float(np.nanmean(abs_arr)),
        "p95_abs": float(np.nanpercentile(abs_arr, 95)),
        "p99_abs": float(np.nanpercentile(abs_arr, 99)),
        "max_abs": float(np.nanmax(abs_arr)),
        "channel_energy_mean": float(np.nanmean(channel_energy)),
        "channel_energy_std": float(np.nanstd(channel_energy)),
        "channel_energy_p95": float(np.nanpercentile(channel_energy, 95)),
        "channel_mean_spread": float(np.nanstd(channel_mean)),
        "temporal_diff_rms": float(np.sqrt(np.nanmean(np.square(diffs)))) if diffs.size else 0.0,
    }


def _add_rainfall_features(features: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    rain = rainfall_timeseries(raw_dir=raw_dir).sort_values("timestamp")
    rain = rain.set_index("timestamp")
    rain["rain_1h_mm"] = rain["rainfall_mm_30min"].rolling("1h", min_periods=1).sum()
    rain["rain_6h_mm"] = rain["rainfall_mm_30min"].rolling("6h", min_periods=1).sum()
    rain["rain_24h_mm"] = rain["rainfall_mm_30min"].rolling("24h", min_periods=1).sum()
    rain = rain.reset_index()
    return pd.merge_asof(
        features.sort_values("window_end"),
        rain[["timestamp", "rainfall_mm_30min", "rain_1h_mm", "rain_6h_mm", "rain_24h_mm"]],
        left_on="window_end",
        right_on="timestamp",
        direction="backward",
    ).drop(columns=["timestamp"])


def _add_saa_reference(features: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    start = features["window_start"].min()
    end = features["window_end"].max()
    saa = saa_relative_movement_between(start, end, raw_dir=raw_dir)
    wide = saa.pivot_table(
        index="timestamp",
        columns="lobe",
        values=["relative_max_displacement", "relative_mean_displacement"],
        aggfunc="max",
    )
    wide.columns = [f"saa_{metric}_{lobe}" for metric, lobe in wide.columns]
    wide = wide.reset_index().sort_values("timestamp")
    merged = pd.merge_asof(
        features.sort_values("window_end"),
        wide,
        left_on="window_end",
        right_on="timestamp",
        direction="nearest",
    )
    window_ns = merged["window_end"].astype("int64")
    timestamp_ns = merged["timestamp"].astype("int64")
    tolerance_ns = 45 * 60 * 1_000_000_000
    outside_tolerance = merged["timestamp"].isna() | ((window_ns - timestamp_ns).abs() > tolerance_ns)
    saa_cols = [col for col in merged.columns if col.startswith("saa_")]
    merged.loc[outside_tolerance, saa_cols] = np.nan
    return merged.drop(columns=["timestamp"])


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/hollin_hill"), "--raw-dir"),
    output: Path = typer.Option(Path("data/processed/hollin_hill/window_features_60s.csv"), "--output"),
    window_seconds: int = typer.Option(60, "--window-seconds"),
    overlap: float = typer.Option(0.5, "--overlap"),
    sections: str = typer.Option("1,2,3,4,5,6", "--sections"),
) -> None:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1).")
    section_ids = [int(part.strip()) for part in sections.split(",") if part.strip()]
    rows: list[dict[str, object]] = []

    for section in section_ids:
        da = open_section(section, kind="srate", raw_dir=raw_dir)
        fs = 1.0 / (
            np.diff(da["time"].values[:2]).astype("timedelta64[ns]").astype(float)[0] / 1e9
        )
        window_samples = int(round(window_seconds * fs))
        step_samples = max(1, int(round(window_samples * (1.0 - overlap))))
        values = da.values
        times = pd.to_datetime(da["time"].values)
        channels = da["channels"].values

        for start in range(0, values.shape[0] - window_samples + 1, step_samples):
            end = start + window_samples
            row = _robust_window_features(values[start:end])
            row.update(
                {
                    "section": section,
                    "window_start": times[start],
                    "window_end": times[end - 1],
                    "start_sample": start,
                    "end_sample": end - 1,
                    "window_seconds": window_seconds,
                    "n_channels": int(values.shape[1]),
                    "channel_start": int(channels[0]),
                    "channel_end": int(channels[-1]),
                }
            )
            rows.append(row)
        da.close()
        print(f"Processed section {section}: {len(rows)} cumulative windows")

    features = pd.DataFrame(rows)
    features = _add_rainfall_features(features, raw_dir=raw_dir)
    features = _add_saa_reference(features, raw_dir=raw_dir)
    numeric = features.select_dtypes(include=[np.number]).columns
    features[numeric] = features[numeric].replace([np.inf, -np.inf], np.nan)

    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    print(f"Wrote Hollin Hill window features: {output} ({len(features)} rows)")


if __name__ == "__main__":
    app()
