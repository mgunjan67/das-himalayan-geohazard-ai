"""Synthetic DAS generator for software testing only.

The generated signals are intentionally simple and labeled synthetic. They are
not a replacement for real DAS acquisitions and must not be used as scientific
evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import typer
from scipy.signal import chirp

from .config import project_root
from .utils import set_random_seed

app = typer.Typer(help="Create synthetic mini-DAS HDF5 files for tests and demos.")


def _event_mask(n_samples: int, start: int, end: int) -> np.ndarray:
    mask = np.zeros(n_samples, dtype=bool)
    mask[max(0, start) : min(n_samples, end)] = True
    return mask


def create_synthetic_das(
    output_path: str | Path = "data/raw/synthetic/synthetic_das.h5",
    samples: int = 4096,
    channels: int = 128,
    fs: float = 200.0,
    seed: int = 42,
) -> Path:
    """Create a small labeled HDF5 DAS array with multiple synthetic hazards."""

    set_random_seed(seed)
    output = Path(output_path)
    if not output.is_absolute():
        output = project_root() / output
    output.parent.mkdir(parents=True, exist_ok=True)

    t = np.arange(samples, dtype=np.float64) / fs
    x = np.linspace(0.0, 1270.0, channels, dtype=np.float64)
    data = 0.06 * np.random.randn(samples, channels).astype(np.float32)
    labels = np.full(samples, "background", dtype=h5py.string_dtype("utf-8"))
    events: list[dict[str, object]] = []

    # Low-frequency runoff-like broadband hum over many channels.
    runoff = (0.18 * np.sin(2 * np.pi * 1.2 * t) + 0.08 * np.sin(2 * np.pi * 3.1 * t))
    runoff_mask = _event_mask(samples, int(0.12 * samples), int(0.35 * samples))
    data[runoff_mask] += runoff[runoff_mask, None].astype(np.float32)
    labels[runoff_mask] = "glacier_runoff_surge"
    events.append({"label": "glacier_runoff_surge", "start_sample": int(np.where(runoff_mask)[0][0]), "end_sample": int(np.where(runoff_mask)[0][-1])})

    # Icequake burst: short high-frequency packet localized in space.
    ice_center = int(0.48 * samples)
    ice_len = int(0.08 * fs)
    ice_idx = np.arange(max(0, ice_center - ice_len), min(samples, ice_center + ice_len))
    envelope = np.hanning(len(ice_idx))
    burst = 0.9 * envelope * np.sin(2 * np.pi * 45.0 * t[ice_idx])
    spatial = np.exp(-0.5 * ((np.arange(channels) - channels * 0.65) / 8.0) ** 2)
    data[ice_idx] += np.outer(burst, spatial).astype(np.float32)
    labels[ice_idx] = "icequake_cluster"
    events.append({"label": "icequake_cluster", "start_sample": int(ice_idx[0]), "end_sample": int(ice_idx[-1])})

    # Seismic diagonal arrival across channels.
    seismic_start = int(0.58 * samples)
    for c in range(channels):
        arrival = seismic_start + int(c * 1.5)
        width = int(0.18 * fs)
        idx = np.arange(arrival, min(samples, arrival + width))
        if len(idx) > 3:
            packet = 0.35 * np.hanning(len(idx)) * chirp(t[: len(idx)], f0=18, f1=5, t1=t[len(idx) - 1])
            data[idx, c] += packet.astype(np.float32)
            labels[idx] = "seismic_event"
    events.append({"label": "seismic_event", "start_sample": seismic_start, "end_sample": min(samples - 1, seismic_start + int(channels * 1.5) + int(0.18 * fs))})

    # Slow coherent landslide deformation with spatial gradient.
    ls_start = int(0.78 * samples)
    ls_idx = np.arange(ls_start, samples)
    slow = 0.28 * np.sin(2 * np.pi * 0.35 * t[ls_idx]) + 0.35 * np.linspace(0, 1, len(ls_idx))
    spatial_gradient = np.linspace(-0.5, 1.0, channels)
    data[ls_idx] += np.outer(slow, spatial_gradient).astype(np.float32)
    labels[ls_idx] = "landslide_precursor"
    events.append({"label": "landslide_precursor", "start_sample": int(ls_idx[0]), "end_sample": int(ls_idx[-1])})

    with h5py.File(output, "w") as h5:
        h5.create_dataset("data", data=data, compression="gzip")
        h5.create_dataset("time", data=t)
        h5.create_dataset("distance", data=x)
        h5.create_dataset("labels", data=labels)
        events_group = h5.create_group("events")
        events_group.attrs["json"] = json.dumps(events)
        h5.attrs["sampling_rate_hz"] = fs
        h5.attrs["dataset_kind"] = "synthetic"
        h5.attrs["warning"] = "Synthetic mini-DAS dataset for pipeline testing only; not real scientific data."
        h5.attrs["shape"] = json.dumps({"time_samples": samples, "channels": channels})
        h5.attrs["seed"] = seed
    return output


@app.command()
def main(
    output: Path = typer.Option(Path("data/raw/synthetic/synthetic_das.h5"), "--output", "-o"),
    samples: int = typer.Option(4096, "--samples"),
    channels: int = typer.Option(128, "--channels"),
    fs: float = typer.Option(200.0, "--fs"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    path = create_synthetic_das(output, samples=samples, channels=channels, fs=fs, seed=seed)
    typer.echo(f"Wrote synthetic testing dataset: {path}")
    typer.echo("Reminder: this file is synthetic and is not real scientific data.")


if __name__ == "__main__":
    app()
