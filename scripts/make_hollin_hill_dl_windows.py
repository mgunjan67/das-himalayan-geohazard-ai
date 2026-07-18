from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
import yaml

from das_geohazard.hollin_hill import open_section

app = typer.Typer()

POSITIVE_PHASES = {
    "head_scarp_initiation",
    "rupture_triggering",
    "retrogression_and_peak_deformation",
}


def _load_phase_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for phase in config["phase_definitions"]:
        phase["start"] = pd.Timestamp(phase["start"])
        phase["end"] = pd.Timestamp(phase["end"])
    return config


def _assign_phase(timestamps: pd.Series, phases: list[dict[str, Any]]) -> pd.Series:
    assigned = pd.Series("unlabeled", index=timestamps.index, dtype=object)
    for phase in phases:
        mask = (timestamps >= phase["start"]) & (timestamps < phase["end"])
        assigned.loc[mask] = phase["name"]
    return assigned


def _parse_sections(value: str) -> list[int]:
    sections = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not sections:
        raise ValueError("At least one section is required.")
    return sections


def _robust_section_scale(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    center = float(np.median(finite))
    scale = float(np.median(np.abs(finite - center)) * 1.4826)
    return center, max(scale, 1e-12)


def _resample_window(arr: np.ndarray, time_samples: int, channel_samples: int) -> np.ndarray:
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected a 2D time x channel window, got shape={arr.shape}")
    time_idx = np.linspace(0, arr.shape[0] - 1, time_samples).round().astype(int)
    channel_idx = np.linspace(0, arr.shape[1] - 1, channel_samples).round().astype(int)
    return arr[np.ix_(time_idx, channel_idx)]


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/hollin_hill"), "--raw-dir"),
    features: Path = typer.Option(Path("data/processed/hollin_hill/window_features_60s.csv"), "--features"),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    output: Path = typer.Option(Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"), "--output"),
    metadata_output: Path = typer.Option(
        Path("data/processed/hollin_hill/dl_windows_300s_5min_metadata.csv"),
        "--metadata-output",
    ),
    summary_output: Path = typer.Option(
        Path("data/processed/hollin_hill/dl_windows_300s_5min_summary.json"),
        "--summary-output",
    ),
    sections: str = typer.Option("1,2,3,4,5,6", "--sections"),
    context_seconds: int = typer.Option(300, "--context-seconds", min=30),
    stride_seconds: int = typer.Option(300, "--stride-seconds", min=30),
    time_samples: int = typer.Option(96, "--time-samples", min=16),
    channel_samples: int = typer.Option(96, "--channel-samples", min=16),
    baseline_hours: float = typer.Option(18.0, "--baseline-hours", min=1.0),
    valid_fraction: float = typer.Option(0.5, "--valid-fraction", min=0.0, max=1.0),
    clip_value: float = typer.Option(8.0, "--clip-value", min=1.0),
    normalization_mode: str = typer.Option(
        "section_specific",
        "--normalization-mode",
        help="section_specific or training_sections_pooled",
    ),
    normalization_fit_sections: str = typer.Option(
        "1,2,3,4", "--normalization-fit-sections"
    ),
) -> None:
    config = _load_phase_config(phase_config)
    section_ids = _parse_sections(sections)
    feature_df = pd.read_csv(features, parse_dates=["window_start", "window_end"])
    if "valid_fraction" in feature_df.columns:
        feature_df = feature_df[feature_df["valid_fraction"] >= valid_fraction].copy()
    feature_df["phase"] = _assign_phase(feature_df["window_end"], config["phase_definitions"])
    feature_df = feature_df[feature_df["phase"] != "unlabeled"].copy()
    feature_df["target"] = feature_df["phase"].isin(POSITIVE_PHASES).astype(int)

    tensors: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    stride = timedelta(seconds=int(stride_seconds))
    context = timedelta(seconds=int(context_seconds))
    if normalization_mode not in {"section_specific", "training_sections_pooled"}:
        raise ValueError(
            "normalization_mode must be section_specific or training_sections_pooled."
        )
    fit_section_ids = _parse_sections(normalization_fit_sections)
    pooled_parameters: tuple[float, float] | None = None
    fit_section_parameters: list[dict[str, float | int]] = []
    if normalization_mode == "training_sections_pooled":
        for fit_section in fit_section_ids:
            da = open_section(fit_section, kind="srate", raw_dir=raw_dir)
            time_values = pd.to_datetime(da["time"].values)
            baseline_end = pd.Timestamp(time_values[0]) + timedelta(hours=float(baseline_hours))
            baseline_values = da.values[time_values <= baseline_end]
            center, scale = _robust_section_scale(baseline_values)
            fit_section_parameters.append(
                {"section": int(fit_section), "center": center, "scale": scale}
            )
            da.close()
        pooled_parameters = (
            float(np.median([row["center"] for row in fit_section_parameters])),
            float(np.median([row["scale"] for row in fit_section_parameters])),
        )

    for section in section_ids:
        section_features = feature_df[feature_df["section"] == section].sort_values("window_end").copy()
        if section_features.empty:
            continue

        selected_rows = []
        last_time: pd.Timestamp | None = None
        for row in section_features.itertuples(index=False):
            window_end = pd.Timestamp(row.window_end)
            if last_time is None or window_end - last_time >= stride:
                selected_rows.append(row)
                last_time = window_end

        da = open_section(section, kind="srate", raw_dir=raw_dir)
        time_values = pd.to_datetime(da["time"].values)
        first_time = pd.Timestamp(time_values[0])
        if pooled_parameters is None:
            baseline_end = first_time + timedelta(hours=float(baseline_hours))
            baseline_mask = time_values <= baseline_end
            baseline_values = da.values[baseline_mask]
            center, scale = _robust_section_scale(baseline_values)
        else:
            center, scale = pooled_parameters

        made = 0
        for row in selected_rows:
            window_end = pd.Timestamp(row.window_end)
            window_start = window_end - context + timedelta(seconds=1)
            if window_start < first_time:
                continue
            subset = da.sel(time=slice(window_start.to_datetime64(), window_end.to_datetime64()))
            if subset.sizes["time"] < max(2, int(context_seconds * 0.8)):
                continue
            arr = subset.values.astype("float32", copy=False)
            arr = np.nan_to_num(arr, nan=center, posinf=center, neginf=center)
            arr = _resample_window(arr, time_samples=time_samples, channel_samples=channel_samples)
            arr = np.clip((arr - center) / scale, -clip_value, clip_value).astype("float16")
            tensors.append(arr)
            rows.append(
                {
                    "section": int(section),
                    "normalization_mode": normalization_mode,
                    "window_start": window_start.isoformat(),
                    "window_end": window_end.isoformat(),
                    "phase": row.phase,
                    "target": int(row.target),
                    "rainfall_mm_30min": float(row.rainfall_mm_30min),
                    "rain_1h_mm": float(row.rain_1h_mm),
                    "rain_6h_mm": float(row.rain_6h_mm),
                    "rain_24h_mm": float(row.rain_24h_mm),
                    "saa_relative_max_displacement_eastern": float(
                        row.saa_relative_max_displacement_eastern
                    ),
                    "saa_relative_max_displacement_western": float(
                        row.saa_relative_max_displacement_western
                    ),
                }
            )
            made += 1
        da.close()
        print(f"Prepared section {section}: {made} DL windows")

    if not tensors:
        raise ValueError("No DL windows were generated.")

    x = np.stack(tensors, axis=0)
    metadata = pd.DataFrame(rows)
    rain_features = metadata[["rainfall_mm_30min", "rain_1h_mm", "rain_6h_mm", "rain_24h_mm"]].to_numpy(
        dtype=np.float32
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        x=x,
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
    )
    metadata.to_csv(metadata_output, index=False)
    summary = {
        "dataset": "Hollin Hill real DAS strain-rate tensor windows",
        "output": str(output),
        "n_windows": int(len(metadata)),
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "context_seconds": context_seconds,
        "stride_seconds": stride_seconds,
        "time_samples": time_samples,
        "channel_samples": channel_samples,
        "positive_phases": sorted(POSITIVE_PHASES),
        "sections": section_ids,
        "normalization_mode": normalization_mode,
        "normalization_fit_sections": fit_section_ids
        if normalization_mode == "training_sections_pooled"
        else section_ids,
        "normalization_uses_held_out_section_calibration": normalization_mode
        == "section_specific",
        "normalization_center": pooled_parameters[0]
        if pooled_parameters is not None
        else None,
        "normalization_scale": pooled_parameters[1]
        if pooled_parameters is not None
        else None,
        "normalization_fit_section_parameters": fit_section_parameters,
        "target_positive_fraction": float(metadata["target"].mean()),
        "note": "Real-data DL tensor dataset. Synthetic data is not used.",
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote DL tensor dataset: {output} shape={x.shape} dtype={x.dtype}")
    print(f"Wrote DL metadata: {metadata_output}")
    print(f"Wrote DL summary: {summary_output}")


if __name__ == "__main__":
    app()
