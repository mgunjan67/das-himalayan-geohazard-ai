from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import typer
import yaml

from das_geohazard.evaluation_audit import (
    alert_episodes_time_aware,
    first_episode_start_at_or_after,
    persistent_states_time_aware,
)
from das_geohazard.hollin_hill import open_section

app = typer.Typer(add_completion=False)


def _read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else Path.cwd() / value


def _channel_geometry(data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    x = np.asarray(data["x"].values, dtype=float)
    y = np.asarray(data["y"].values, dtype=float)
    z = np.asarray(data["z"].values, dtype=float)
    channels = np.asarray(data["channels"].values, dtype=int)
    along_cable = np.asarray(data["X"].values, dtype=float)
    reversed_to_downslope = bool(z[0] < z[-1])
    if reversed_to_downslope:
        x, y, z, channels, along_cable = (
            x[::-1],
            y[::-1],
            z[::-1],
            channels[::-1],
            along_cable[::-1],
        )
        distance = along_cable[0] - along_cable
    else:
        distance = along_cable - along_cable[0]
    if z[0] <= z[-1]:
        raise ValueError("Cable orientation rule did not place the upslope endpoint first.")
    return x, y, z, distance, reversed_to_downslope


def _physical_blocks(
    windows: np.ndarray,
    distance: np.ndarray,
    *,
    temporal_bins: int,
    temporal_bin_seconds: int,
    spatial_bins: int,
    spatial_bin_metres: float,
    minimum_valid_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_windows, context_samples, _ = windows.shape
    expected = temporal_bins * temporal_bin_seconds
    if context_samples != expected:
        raise ValueError(f"Expected {expected} context samples, received {context_samples}.")
    time_blocks = windows.reshape(n_windows, temporal_bins, temporal_bin_seconds, -1)
    output = np.full((n_windows, temporal_bins, spatial_bins), np.nan, dtype=np.float32)
    mask = np.zeros_like(output, dtype=bool)
    for spatial_index in range(spatial_bins):
        lower = spatial_index * spatial_bin_metres
        upper = lower + spatial_bin_metres
        channel_mask = (distance >= lower) & (distance < upper)
        if spatial_index == spatial_bins - 1:
            channel_mask = (distance >= lower) & (distance <= upper)
        if not channel_mask.any():
            continue
        values = time_blocks[..., channel_mask]
        fraction = np.isfinite(values).mean(axis=(2, 3))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            averaged = np.nanmean(values, axis=(2, 3))
        valid = fraction >= minimum_valid_fraction
        output[..., spatial_index] = np.where(valid, averaged, np.nan).astype(np.float32)
        mask[..., spatial_index] = valid
    return output, mask


def _nearest_square(windows: np.ndarray, samples: int = 96) -> tuple[np.ndarray, np.ndarray]:
    time_index = np.linspace(0, windows.shape[1] - 1, samples).round().astype(int)
    channel_index = np.linspace(0, windows.shape[2] - 1, samples).round().astype(int)
    square = windows[:, time_index][:, :, channel_index]
    mask = np.isfinite(square)
    # Float16 cannot represent the source scale, so the traceability cache is in ns^-1.
    square_ns = (square * 1e9).astype(np.float16)
    return square_ns, mask


def _make_dataset(config: dict[str, Any]) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    hollin = config["hollin_hill"]
    spec = hollin["physical_tensor"]
    context = int(spec["context_seconds"])
    stride = int(spec["stride_seconds"])
    if context != stride:
        raise ValueError("This physical audit requires non-overlapping context windows.")
    physical_parts: list[np.ndarray] = []
    physical_mask_parts: list[np.ndarray] = []
    square_parts: list[np.ndarray] = []
    square_mask_parts: list[np.ndarray] = []
    metadata_rows: list[dict[str, object]] = []
    geometry_rows: list[dict[str, object]] = []

    for section in range(1, 7):
        data = open_section(section, kind="srate", raw_dir=_project_path(hollin["raw_dir"]))
        time = pd.DatetimeIndex(pd.to_datetime(data["time"].values))
        values = np.asarray(data.values, dtype=np.float32)
        x, y, z, distance, reversed_to_downslope = _channel_geometry(data)
        if reversed_to_downslope:
            values = values[:, ::-1]
        n_windows = len(time) // context
        used_samples = n_windows * context
        windows = values[:used_samples].reshape(n_windows, context, values.shape[1])
        physical, physical_mask = _physical_blocks(
            windows,
            distance,
            temporal_bins=int(spec["temporal_bins"]),
            temporal_bin_seconds=int(spec["temporal_bin_seconds"]),
            spatial_bins=int(spec["spatial_bins"]),
            spatial_bin_metres=float(spec["spatial_bin_metres"]),
            minimum_valid_fraction=float(spec["minimum_valid_fraction"]),
        )
        square, square_mask = _nearest_square(windows)
        physical_parts.append(physical)
        physical_mask_parts.append(physical_mask)
        square_parts.append(square)
        square_mask_parts.append(square_mask)

        for index in range(n_windows):
            start_index = index * stride
            end_index = start_index + context - 1
            metadata_rows.append(
                {
                    "record_id": f"hollin_s{section}_{time[end_index].strftime('%Y%m%dT%H%M%S')}",
                    "section": section,
                    "window_start": time[start_index],
                    "window_end": time[end_index],
                    "score_available_at": time[end_index],
                    "latest_input_timestamp": time[end_index],
                    "context_seconds": context,
                    "stride_seconds": stride,
                    "physical_valid_fraction": float(physical_mask[index].mean()),
                    "square_valid_fraction": float(square_mask[index].mean()),
                    "source_units": "s^-1",
                    "orientation": "upslope_to_downslope",
                    "future_value_interpolation": False,
                    "estimand_label": "single_event_preprocessing_ablation_window",
                }
            )
        channels = np.asarray(data["channels"].values, dtype=int)
        if reversed_to_downslope:
            channels = channels[::-1]
        for index in range(len(channels)):
            geometry_rows.append(
                {
                    "section": section,
                    "channel": int(channels[index]),
                    "easting_m": float(x[index]),
                    "northing_m": float(y[index]),
                    "elevation_m": float(z[index]),
                    "distance_from_upslope_m": float(distance[index]),
                    "inside_152m_physical_grid": bool(
                        distance[index]
                        < float(spec["spatial_bins"]) * float(spec["spatial_bin_metres"])
                    ),
                    "orientation": "upslope_to_downslope",
                    "coordinate_system": str(data.attrs.get("coordinate system", "OSGB36")),
                }
            )
        data.close()
        print(
            f"Prepared section {section}: {n_windows} windows, "
            f"{distance[-1]:.1f} m, valid={physical_mask.mean():.3f}"
        )

    arrays = {
        "physical_s_inverse": np.concatenate(physical_parts, axis=0),
        "physical_mask": np.concatenate(physical_mask_parts, axis=0),
        "square_nanostrain_per_s": np.concatenate(square_parts, axis=0),
        "square_mask": np.concatenate(square_mask_parts, axis=0),
    }
    metadata = pd.DataFrame(metadata_rows)
    geometry = pd.DataFrame(geometry_rows)
    if (metadata["latest_input_timestamp"] > metadata["score_available_at"]).any():
        raise ValueError("A physical tensor uses future data.")
    counts = metadata.groupby("window_end")["section"].nunique()
    if not (counts == 6).all():
        raise ValueError("Each physical-grid timestamp must contain all six cable sections.")
    return arrays, metadata, geometry


def _save_dataset(
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    geometry: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Path]:
    processed_root = _project_path(config["revision"]["processed_root"])
    processed_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "dataset": processed_root / "hollin_physical_grid_and_square_cache.npz",
        "metadata": processed_root / "hollin_physical_grid_metadata.csv",
        "geometry": processed_root / "hollin_cable_geometry.csv",
        "summary": processed_root / "hollin_physical_grid_summary.json",
    }
    np.savez_compressed(
        paths["dataset"],
        **arrays,
        record_id=metadata["record_id"].to_numpy(dtype=object),
        section=metadata["section"].to_numpy(np.int16),
        window_start=metadata["window_start"].astype(str).to_numpy(dtype=object),
        window_end=metadata["window_end"].astype(str).to_numpy(dtype=object),
        physical_units=np.array("s^-1"),
        square_cache_units=np.array("10^-9 s^-1"),
        square_cache_scale_to_s_inverse=np.array(1e-9, dtype=np.float64),
        physical_shape=np.array([60, 38], dtype=np.int16),
        square_shape=np.array([96, 96], dtype=np.int16),
        no_future_interpolation=np.array(True),
    )
    metadata.to_csv(paths["metadata"], index=False)
    geometry.to_csv(paths["geometry"], index=False)
    spec = config["hollin_hill"]["physical_tensor"]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "records": int(len(metadata)),
        "unique_timestamps": int(metadata["window_end"].nunique()),
        "sections": int(metadata["section"].nunique()),
        "physical_shape": [int(value) for value in arrays["physical_s_inverse"].shape],
        "padding_mask_shape": [int(value) for value in arrays["physical_mask"].shape],
        "comparison_square_shape": [int(value) for value in arrays["square_nanostrain_per_s"].shape],
        "temporal_bin_seconds": int(spec["temporal_bin_seconds"]),
        "spatial_bin_metres": float(spec["spatial_bin_metres"]),
        "orientation": spec["orientation"],
        "orientation_rule": spec["orientation_rule"],
        "physical_units": spec["units"],
        "future_value_interpolation": False,
        "maximum_source_section_length_m": float(
            geometry.groupby("section")["distance_from_upslope_m"].max().max()
        ),
        "maximum_unrepresented_tail_m": float(
            max(
                0.0,
                geometry.groupby("section")["distance_from_upslope_m"].max().max()
                - float(spec["spatial_bins"]) * float(spec["spatial_bin_metres"]),
            )
        ),
        "outputs": {name: str(path) for name, path in paths.items() if name != "summary"},
    }
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return paths


def _plot_site_and_waterfalls(
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    geometry: pd.DataFrame,
    output: Path,
) -> None:
    fig = plt.figure(figsize=(14, 7.2), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25])
    site_axis = fig.add_subplot(grid[0, 0])
    workflow_axis = fig.add_subplot(grid[0, 1])
    section_colors = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#7B2CBF", "#5A5A5A"]
    for color, (section, group) in zip(
        section_colors, geometry.groupby("section", sort=True), strict=True
    ):
        site_axis.plot(group["easting_m"], group["northing_m"], color=color, lw=2, label=f"Section {section}")
        site_axis.scatter(group.iloc[0]["easting_m"], group.iloc[0]["northing_m"], color=color, s=24, zorder=3)
        site_axis.annotate(
            f"S{section}",
            (group.iloc[0]["easting_m"], group.iloc[0]["northing_m"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
        site_axis.annotate(
            "",
            xy=(group.iloc[-1]["easting_m"], group.iloc[-1]["northing_m"]),
            xytext=(group.iloc[-8]["easting_m"], group.iloc[-8]["northing_m"]),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5},
        )
    site_axis.set_aspect("equal", adjustable="datalim")
    site_axis.set_xlabel("OSGB easting (m)")
    site_axis.set_ylabel("OSGB northing (m)")
    site_axis.set_title("a  Public cable coordinates", loc="left", fontweight="bold")
    site_axis.legend(ncol=2, fontsize=8, loc="best")
    site_axis.grid(alpha=0.2)
    site_axis.text(
        0.02,
        0.02,
        "Dots: upslope endpoints; arrows: downslope orientation",
        transform=site_axis.transAxes,
        fontsize=8,
    )

    workflow_axis.axis("off")
    workflow_axis.set_title(
        "b  Finite-record evaluation framework",
        loc="left",
        fontweight="bold",
        pad=12,
    )
    labels = [
        ("Claim", "What engineering statement is intended?"),
        ("Unit", "Event, episode, timestamp, or augmented group"),
        ("Split", "Group/time partition with explicit purge"),
        ("Target", "Provenance and timing uncertainty"),
        ("Metric", "Burden, declaration latency, or catalog agreement"),
        ("Interpretation", "State what the record cannot establish"),
    ]
    y_positions = np.linspace(0.88, 0.12, len(labels))
    box_colors = ["#DCEAF4", "#E4F1EA", "#FFF0D4", "#F7DFDF", "#E8E0F2", "#E7E7E7"]
    for index, ((heading, detail), y, facecolor) in enumerate(
        zip(labels, y_positions, box_colors, strict=True)
    ):
        workflow_axis.text(
            0.08,
            y,
            heading,
            transform=workflow_axis.transAxes,
            ha="left",
            va="center",
            fontsize=11,
            fontweight="bold",
            bbox={"boxstyle": "square,pad=0.45", "facecolor": facecolor, "edgecolor": "#4B5560"},
        )
        workflow_axis.text(
            0.32,
            y,
            detail,
            transform=workflow_axis.transAxes,
            ha="left",
            va="center",
            fontsize=10,
        )
        if index < len(labels) - 1:
            workflow_axis.annotate(
                "",
                xy=(0.16, y_positions[index + 1] + 0.035),
                xytext=(0.16, y - 0.045),
                xycoords=workflow_axis.transAxes,
                arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#4B5560"},
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=500)
    plt.close(fig)


def _robust_parameters(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Cannot normalize an array without finite pre-rain values.")
    center = float(np.median(finite))
    scale = float(np.median(np.abs(finite - center)) * 1.4826)
    scale_floor = max(float(np.quantile(np.abs(finite), 0.5)) * 1e-6, 1e-20)
    return center, max(scale, scale_floor)


def _normalize(
    values: np.ndarray,
    valid_mask: np.ndarray,
    metadata: pd.DataFrame,
    pre_rain_mask: np.ndarray,
    mode: str,
    clip: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    output = np.zeros(values.shape, dtype=np.float32)
    rows: list[dict[str, object]] = []
    if mode == "pooled":
        groups = [("all", np.ones(len(metadata), dtype=bool))]
    elif mode == "section_specific":
        groups = [
            (str(section), metadata["section"].to_numpy() == section)
            for section in sorted(metadata["section"].unique())
        ]
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")
    for group_name, group_mask in groups:
        calibration_records = group_mask & pre_rain_mask
        calibration_values = values[calibration_records]
        calibration_valid = valid_mask[calibration_records]
        center, scale = _robust_parameters(calibration_values[calibration_valid])
        standardized = (values[group_mask].astype(np.float32) - center) / scale
        standardized = np.clip(standardized, -clip, clip)
        standardized[~valid_mask[group_mask]] = 0.0
        output[group_mask] = standardized
        rows.append(
            {
                "normalization": mode,
                "section": group_name,
                "center": center,
                "scale": scale,
                "pre_rain_records": int(calibration_records.sum()),
                "uses_post_rain_data": False,
            }
        )
    return output, pd.DataFrame(rows)


class _ArrayDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, values: np.ndarray, mask: np.ndarray, indices: np.ndarray) -> None:
        self.values = values
        self.mask = mask
        self.indices = np.asarray(indices, dtype=int)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.indices[index]
        return (
            torch.from_numpy(self.values[row][None]),
            torch.from_numpy(self.mask[row][None].astype(np.float32)),
        )


class _TinyMaskedAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(4, 8, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(8, 1, kernel_size=3, padding=1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(values)
        decoded = self.decoder(encoded)
        return F.interpolate(decoded, size=values.shape[-2:], mode="bilinear", align_corners=False)


def _masked_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    numerator = ((prediction - target) ** 2 * mask).flatten(1).sum(dim=1)
    denominator = mask.flatten(1).sum(dim=1).clamp_min(1.0)
    return (numerator / denominator).mean()


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fit_and_score(
    values: np.ndarray,
    mask: np.ndarray,
    fit_indices: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    _set_seed(seed)
    model = _TinyMaskedAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        _ArrayDataset(values, mask, fit_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    final_loss = np.nan
    model.train()
    for _ in range(epochs):
        epoch_losses = []
        for batch_values, batch_mask in train_loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_values)
            loss = _masked_loss(prediction, batch_values, batch_mask)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        final_loss = float(np.mean(epoch_losses))

    score = np.empty(len(values), dtype=np.float64)
    evaluation_loader = DataLoader(
        _ArrayDataset(values, mask, np.arange(len(values))),
        batch_size=max(batch_size, 128),
        shuffle=False,
        num_workers=0,
    )
    cursor = 0
    model.eval()
    with torch.no_grad():
        for batch_values, batch_mask in evaluation_loader:
            batch_values = batch_values.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)
            prediction = model(batch_values)
            numerator = ((prediction - batch_values) ** 2 * batch_mask).flatten(1).sum(dim=1)
            denominator = batch_mask.flatten(1).sum(dim=1).clamp_min(1.0)
            batch_score = (numerator / denominator).detach().cpu().numpy()
            score[cursor : cursor + len(batch_score)] = batch_score
            cursor += len(batch_score)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return score, final_loss


def _aggregate_score(metadata: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    frame = metadata[["window_end", "section"]].copy()
    frame["section_reconstruction_error"] = score
    rows = []
    for timestamp, group in frame.groupby("window_end", sort=True):
        values = np.sort(group["section_reconstruction_error"].to_numpy(float))
        if len(values) != 6:
            raise ValueError("Ablation aggregation requires six sections per timestamp.")
        rows.append(
            {
                "timestamp": pd.Timestamp(timestamp),
                "slope_reconstruction_error": float(values[-2:].mean()),
            }
        )
    return pd.DataFrame(rows)


def _ablation_metrics(
    aggregate: pd.DataFrame,
    *,
    threshold_start: pd.Timestamp,
    rainfall_start: pd.Timestamp,
    calibration_end: pd.Timestamp,
    head_scarp_point: pd.Timestamp,
    rupture_point: pd.Timestamp,
    quantile: float,
    persistence_steps: int,
    stride_seconds: int,
) -> dict[str, object]:
    threshold_mask = (
        (aggregate["timestamp"] >= threshold_start)
        & (aggregate["timestamp"] < calibration_end)
    )
    if not threshold_mask.any():
        raise ValueError("The neural ablation has no held-out pre-rain threshold records.")
    threshold = float(
        np.quantile(aggregate.loc[threshold_mask, "slope_reconstruction_error"], quantile)
    )
    states = persistent_states_time_aware(
        aggregate["timestamp"],
        aggregate["slope_reconstruction_error"],
        watch_threshold=threshold,
        high_threshold=threshold,
        persistence_steps=persistence_steps,
        max_gap_seconds=stride_seconds + 0.01,
    )
    active = states >= 2
    post_rain = aggregate["timestamp"] >= rainfall_start
    post_steps = int((active & post_rain.to_numpy()).sum())
    post_available = int(post_rain.sum())
    episodes = alert_episodes_time_aware(
        aggregate["timestamp"],
        np.where(active, 2, 0),
        sample_step_seconds=stride_seconds,
        max_gap_seconds=stride_seconds + 0.01,
    )
    detection = first_episode_start_at_or_after(episodes, head_scarp_point)
    latency = (
        (detection - head_scarp_point).total_seconds() / 3600.0 if not pd.isna(detection) else np.nan
    )
    horizon = (
        (aggregate["timestamp"] >= rupture_point - pd.Timedelta(hours=6))
        & (aggregate["timestamp"] < rupture_point)
    ).to_numpy()
    return {
        "threshold_value": threshold,
        "threshold_calibration_records": int(threshold_mask.sum()),
        "threshold_calibration_max_time": aggregate.loc[threshold_mask, "timestamp"].max(),
        "post_rain_alert_burden_hours": post_steps * stride_seconds / 3600.0,
        "post_rain_alert_occupancy": post_steps / post_available if post_available else np.nan,
        "first_new_alert_episode_after_head_scarp": detection,
        "head_scarp_onset_latency_h": latency,
        "rupture_6h_horizon_occupancy": float(active[horizon].mean()) if horizon.any() else np.nan,
        "pre_onset_alert_counted_as_detection": False,
    }


def _run_ablation(
    arrays: dict[str, np.ndarray], metadata: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    hollin = config["hollin_hill"]
    spec = hollin["physical_tensor"]
    metadata = metadata.copy()
    metadata["window_end"] = pd.to_datetime(metadata["window_end"])
    rainfall_start = pd.Timestamp(hollin["rainfall_start"])
    calibration_end = pd.Timestamp(hollin["calibration_end"])
    fit_end = pd.Timestamp(spec["autoencoder_fit_end"])
    threshold_start = pd.Timestamp(spec["autoencoder_threshold_start"])
    pre_rain_mask = (metadata["window_end"] < calibration_end).to_numpy()
    fit_indices = np.flatnonzero(metadata["window_end"].to_numpy() < np.datetime64(fit_end))
    if not len(fit_indices):
        raise ValueError("No pre-rain records are available for autoencoder fitting.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Ablation device: {device_name}")

    representation_arrays = {
        "physical_60x38": (
            arrays["physical_s_inverse"].astype(np.float32, copy=False),
            arrays["physical_mask"].astype(bool, copy=False),
            "s^-1",
        ),
        "nearest_square_96x96": (
            arrays["square_nanostrain_per_s"].astype(np.float32),
            arrays["square_mask"].astype(bool, copy=False),
            "10^-9 s^-1",
        ),
    }
    metric_rows: list[dict[str, object]] = []
    normalization_frames: list[pd.DataFrame] = []
    for representation, (raw_values, valid_mask, source_units) in representation_arrays.items():
        for normalization_mode in ("pooled", "section_specific"):
            values, normalization = _normalize(
                raw_values,
                valid_mask,
                metadata,
                pre_rain_mask,
                normalization_mode,
                float(spec["normalization_clip"]),
            )
            normalization["representation"] = representation
            normalization["source_units"] = source_units
            normalization["calibration_end_exclusive"] = calibration_end
            normalization_frames.append(normalization)
            for seed in config["hollin_hill"]["neural_ablation_seeds"]:
                score, final_loss = _fit_and_score(
                    values,
                    valid_mask,
                    fit_indices,
                    seed=int(seed),
                    epochs=int(spec["autoencoder_epochs"]),
                    batch_size=int(spec["autoencoder_batch_size"]),
                    learning_rate=float(spec["autoencoder_learning_rate"]),
                    device=device,
                )
                aggregate = _aggregate_score(metadata, score)
                metrics = _ablation_metrics(
                    aggregate,
                    threshold_start=threshold_start,
                    rainfall_start=rainfall_start,
                    calibration_end=calibration_end,
                    head_scarp_point=pd.Timestamp(hollin["label_intervals"]["head_scarp_onset"]["point"]),
                    rupture_point=pd.Timestamp(hollin["label_intervals"]["rupture_zone_triggering"]["point"]),
                    quantile=float(spec["autoencoder_threshold_quantile"]),
                    persistence_steps=int(spec["autoencoder_persistence_steps"]),
                    stride_seconds=int(spec["stride_seconds"]),
                )
                metric_rows.append(
                    {
                        "estimand_label": "single_event_preprocessing_optimization_variability",
                        "representation": representation,
                        "normalization": normalization_mode,
                        "seed": int(seed),
                        "fit_records": int(len(fit_indices)),
                        "fit_end_exclusive": fit_end,
                        "epochs": int(spec["autoencoder_epochs"]),
                        "final_fit_loss": final_loss,
                        "threshold_quantile": float(spec["autoencoder_threshold_quantile"]),
                        "persistence_steps": int(spec["autoencoder_persistence_steps"]),
                        "claim_scope": "optimization_variability_within_one_event_not_generalization",
                        **metrics,
                    }
                )
                print(
                    f"{representation}/{normalization_mode}/seed={seed}: "
                    f"loss={final_loss:.4f}, burden={metrics['post_rain_alert_burden_hours']:.2f} h"
                )
            del values
    metrics = pd.DataFrame(metric_rows)
    summary = (
        metrics.groupby(["representation", "normalization"], as_index=False)
        .agg(
            seeds=("seed", "count"),
            alert_burden_mean_h=("post_rain_alert_burden_hours", "mean"),
            alert_burden_sd_h=("post_rain_alert_burden_hours", "std"),
            onset_latency_mean_h=("head_scarp_onset_latency_h", "mean"),
            onset_latency_sd_h=("head_scarp_onset_latency_h", "std"),
            rupture_6h_occupancy_mean=("rupture_6h_horizon_occupancy", "mean"),
        )
    )
    pivot = metrics.pivot_table(
        index=["seed", "normalization"],
        columns="representation",
        values=["post_rain_alert_burden_hours", "head_scarp_onset_latency_h"],
    )
    differences = pd.DataFrame(
        {
            "seed": pivot.index.get_level_values("seed"),
            "normalization": pivot.index.get_level_values("normalization"),
            "physical_minus_square_burden_h": (
                pivot["post_rain_alert_burden_hours"]["physical_60x38"]
                - pivot["post_rain_alert_burden_hours"]["nearest_square_96x96"]
            ).to_numpy(),
            "physical_minus_square_onset_latency_h": (
                pivot["head_scarp_onset_latency_h"]["physical_60x38"]
                - pivot["head_scarp_onset_latency_h"]["nearest_square_96x96"]
            ).to_numpy(),
        }
    )
    return metrics, summary, differences, device_name


def _plot_seed_metrics(metrics: pd.DataFrame, output: Path) -> None:
    configs = [
        ("nearest_square_96x96", "pooled"),
        ("nearest_square_96x96", "section_specific"),
        ("physical_60x38", "pooled"),
        ("physical_60x38", "section_specific"),
    ]
    labels = ["Square\npooled", "Square\nsection", "Physical\npooled", "Physical\nsection"]
    colors = ["#7A7A7A", "#3E3E3E", "#0072B2", "#009E73"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for position, ((representation, normalization), label, color) in enumerate(
        zip(configs, labels, colors, strict=True)
    ):
        part = metrics[
            (metrics["representation"] == representation)
            & (metrics["normalization"] == normalization)
        ].sort_values("seed")
        jitter = np.linspace(-0.12, 0.12, len(part))
        axes[0].scatter(
            position + jitter,
            part["post_rain_alert_burden_hours"],
            s=34,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        axes[1].scatter(
            position + jitter,
            part["head_scarp_onset_latency_h"],
            s=34,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
    axes[0].set_ylabel("Post-rain alert burden (h)")
    axes[1].set_ylabel("First post-onset alert latency (h)")
    for axis in axes:
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels)
        axis.grid(alpha=0.22, axis="y")
    axes[0].set_title("Alert burden")
    axes[1].set_title("Onset detection latency")
    fig.suptitle(
        "DAS-only physical preprocessing ablation: every optimization seed",
        fontsize=13,
        fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=500)
    plt.close(fig)


def _plot_representation_comparison(
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    geometry: pd.DataFrame,
    config: dict[str, Any],
    output: Path,
) -> None:
    spec = config["hollin_hill"]["physical_tensor"]
    section = int(spec["illustrative_section"])
    target_time = pd.Timestamp(spec["illustrative_window_end"])
    candidates = metadata[metadata["section"] == section].copy()
    if candidates.empty:
        raise ValueError(f"No physical records are available for section {section}.")
    candidates["time_distance"] = (
        pd.to_datetime(candidates["window_end"]) - target_time
    ).abs()
    selected_index = int(candidates["time_distance"].idxmin())
    selected_time = pd.Timestamp(metadata.loc[selected_index, "window_end"])
    pre_rain = pd.to_datetime(metadata["window_end"]) < pd.Timestamp(
        config["hollin_hill"]["calibration_end"]
    )
    section_mask = metadata["section"].to_numpy() == section
    calibration = pre_rain.to_numpy() & section_mask
    clip = float(spec["normalization_clip"])

    physical = arrays["physical_s_inverse"]
    physical_mask = arrays["physical_mask"]
    square = arrays["square_nanostrain_per_s"].astype(np.float32)
    square_mask = arrays["square_mask"]
    physical_center, physical_scale = _robust_parameters(
        physical[calibration][physical_mask[calibration]]
    )
    square_center, square_scale = _robust_parameters(
        square[calibration][square_mask[calibration]]
    )

    physical_raw = np.where(
        physical_mask[selected_index], physical[selected_index] * 1e9, np.nan
    )
    square_raw = np.where(square_mask[selected_index], square[selected_index], np.nan)
    physical_z = np.where(
        physical_mask[selected_index],
        np.clip(
            (physical[selected_index] - physical_center) / physical_scale,
            -clip,
            clip,
        ),
        np.nan,
    )
    square_z = np.where(
        square_mask[selected_index],
        np.clip((square[selected_index] - square_center) / square_scale, -clip, clip),
        np.nan,
    )
    raw_values = np.concatenate(
        [physical_raw[np.isfinite(physical_raw)], square_raw[np.isfinite(square_raw)]]
    )
    raw_limit = max(0.05, float(np.quantile(np.abs(raw_values), 0.995)))
    section_geometry = geometry[geometry["section"] == section]
    section_length = float(section_geometry["distance_from_upslope_m"].max())

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)
    panels = (
        (physical_raw, "a  Physical block mean, raw", 152.0, raw_limit, r"$10^{-9}$ s$^{-1}$"),
        (square_raw, "b  Legacy nearest square, raw", section_length, raw_limit, r"$10^{-9}$ s$^{-1}$"),
        (physical_z, "c  Physical, section-calibrated", 152.0, clip, "Robust z"),
        (square_z, "d  Legacy square, section-calibrated", section_length, clip, "Robust z"),
    )
    for axis, (values, title, distance, limit, colorbar_label) in zip(
        axes.ravel(), panels, strict=True
    ):
        image = axis.imshow(
            values,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=[0, distance, -300, 0],
        )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Distance downslope (m)")
        axis.set_ylabel("Seconds before window end")
        colorbar = fig.colorbar(image, ax=axis, pad=0.01, fraction=0.04)
        colorbar.set_label(colorbar_label)
    fig.suptitle(
        f"Section {section}, window ending {selected_time:%d %b %Y %H:%M:%S} UTC",
        fontsize=13,
        fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=500)
    plt.close(fig)


@app.command()
def main(
    config_path: Path = typer.Option(
        Path("configs/engineering_geology_revision.yaml"), "--config"
    ),
    skip_training: bool = typer.Option(False, "--skip-training"),
) -> None:
    config = _read_config(config_path)
    arrays, metadata, geometry = _make_dataset(config)
    dataset_paths = _save_dataset(arrays, metadata, geometry, config)
    report_root = _project_path(config["revision"]["output_root"])
    figure_1 = report_root / "figure_1_hollin_site_and_waterfalls.png"
    figure_s2 = report_root / "figure_s2_physical_representation_comparison.png"
    _plot_site_and_waterfalls(arrays, metadata, geometry, figure_1)
    _plot_representation_comparison(arrays, metadata, geometry, config, figure_s2)
    if skip_training:
        print(
            json.dumps(
                {
                    "dataset": str(dataset_paths["dataset"]),
                    "figure_1": str(figure_1),
                    "figure_s2": str(figure_s2),
                },
                indent=2,
            )
        )
        return

    metrics, summary_table, differences, device_name = _run_ablation(arrays, metadata, config)
    paths = {
        **dataset_paths,
        "figure_1": figure_1,
        "figure_s2": figure_s2,
        "metrics": report_root / "supplementary_physical_ablation_seed_metrics.csv",
        "summary_table": report_root / "supplementary_physical_ablation_summary.csv",
        "paired_differences": report_root / "supplementary_physical_ablation_paired_differences.csv",
        "normalization": report_root / "supplementary_physical_normalization_parameters.csv",
        "figure": report_root / "figure_s1_physical_ablation_seeds.png",
        "ablation_summary": report_root / "hollin_physical_ablation_summary.json",
    }
    metrics.to_csv(paths["metrics"], index=False)
    summary_table.to_csv(paths["summary_table"], index=False)
    differences.to_csv(paths["paired_differences"], index=False)
    # Recompute the compact normalization audit without retaining four standardized arrays.
    normalization_rows = []
    metadata_times = pd.to_datetime(metadata["window_end"])
    pre_rain = (metadata_times < pd.Timestamp(config["hollin_hill"]["calibration_end"])).to_numpy()
    for representation, values, mask, units in (
        ("physical_60x38", arrays["physical_s_inverse"], arrays["physical_mask"], "s^-1"),
        ("nearest_square_96x96", arrays["square_nanostrain_per_s"].astype(np.float32), arrays["square_mask"], "10^-9 s^-1"),
    ):
        for mode in ("pooled", "section_specific"):
            _, audit = _normalize(
                values,
                mask,
                metadata,
                pre_rain,
                mode,
                float(config["hollin_hill"]["physical_tensor"]["normalization_clip"]),
            )
            audit["representation"] = representation
            audit["source_units"] = units
            normalization_rows.append(audit)
    pd.concat(normalization_rows, ignore_index=True).to_csv(paths["normalization"], index=False)
    _plot_seed_metrics(metrics, paths["figure"])
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "device": device_name,
        "seeds": [int(value) for value in config["hollin_hill"]["neural_ablation_seeds"]],
        "seed_count_per_configuration": 10,
        "representations": ["nearest_square_96x96", "physical_60x38"],
        "normalizations": ["pooled", "section_specific"],
        "training_and_threshold_data_are_pre_rain": True,
        "future_value_interpolation": False,
        "claim_boundary": (
            "Seed variation is optimization variability for a DAS-only preprocessing ablation "
            "within one event; it is not event-level statistical uncertainty."
        ),
        "outputs": {name: str(path) for name, path in paths.items() if name != "ablation_summary"},
    }
    paths["ablation_summary"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    app()
