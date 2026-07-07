"""Robust DAS file inspection and loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import typer

from .config import project_root

app = typer.Typer(help="Inspect and load DAS HDF5/MiniSEED files.")

DATA_KEYS = ("data", "strain", "strain_rate", "das", "DAS", "traces", "measurements", "X", "RawData")
TIME_KEYS = ("time", "timestamps", "t", "RawDataTime", "gps_time")
DISTANCE_KEYS = ("distance", "channel_distance", "x", "channels", "depth", "position")
LABEL_KEYS = ("labels", "label", "y", "target", "targets")


@dataclass
class DASRecord:
    """Standard in-memory representation: data has shape time x channels."""

    data: np.ndarray
    time: np.ndarray
    distance: np.ndarray
    fs: float
    labels: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None


def _as_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root() / candidate


def inspect_hdf5(path: str | Path) -> list[dict[str, Any]]:
    """Return a recursive inventory of groups/datasets, shapes, dtypes, and attrs."""

    source = _as_path(path)
    if not source.exists():
        raise FileNotFoundError(f"HDF5 file not found: {source}")
    entries: list[dict[str, Any]] = []
    with h5py.File(source, "r") as h5:
        def visitor(name: str, obj: h5py.Dataset | h5py.Group) -> None:
            item: dict[str, Any] = {
                "path": "/" + name,
                "type": "group" if isinstance(obj, h5py.Group) else "dataset",
                "attrs": {k: _jsonable(v) for k, v in obj.attrs.items()},
            }
            if isinstance(obj, h5py.Dataset):
                item["shape"] = obj.shape
                item["dtype"] = str(obj.dtype)
            entries.append(item)

        h5.visititems(visitor)
        root_attrs = {k: _jsonable(v) for k, v in h5.attrs.items()}
        entries.insert(0, {"path": "/", "type": "group", "attrs": root_attrs})
    return entries


def print_hdf5_inventory(path: str | Path) -> None:
    for entry in inspect_hdf5(path):
        shape = f" shape={entry.get('shape')}" if "shape" in entry else ""
        dtype = f" dtype={entry.get('dtype')}" if "dtype" in entry else ""
        print(f"{entry['type']:7s} {entry['path']}{shape}{dtype}")
        if entry.get("attrs"):
            print(f"  attrs: {entry['attrs']}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _dataset_candidates(h5: h5py.File, keys: tuple[str, ...]) -> list[str]:
    matches: list[str] = []

    def visitor(name: str, obj: h5py.Dataset | h5py.Group) -> None:
        if isinstance(obj, h5py.Dataset):
            leaf = Path(name).name
            if leaf in keys or leaf.lower() in {k.lower() for k in keys}:
                matches.append(name)

    h5.visititems(visitor)
    return matches


def guess_das_arrays(path: str | Path) -> list[dict[str, Any]]:
    """Find plausible 2-D time x channel arrays in an arbitrary HDF5 file."""

    candidates: list[dict[str, Any]] = []
    with h5py.File(_as_path(path), "r") as h5:
        def visitor(name: str, obj: h5py.Dataset | h5py.Group) -> None:
            if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 and np.issubdtype(obj.dtype, np.number):
                score = 1
                leaf = Path(name).name
                if leaf in DATA_KEYS or leaf.lower() in {k.lower() for k in DATA_KEYS}:
                    score += 5
                if obj.shape[0] >= obj.shape[-1]:
                    score += 1
                candidates.append({"path": "/" + name, "shape": obj.shape, "dtype": str(obj.dtype), "score": score})

        h5.visititems(visitor)
    return sorted(candidates, key=lambda x: x["score"], reverse=True)


def _read_first(h5: h5py.File, candidates: list[str]) -> np.ndarray | None:
    for name in candidates:
        try:
            return h5[name][()]
        except Exception:
            continue
    return None


def load_hdf5_das(path: str | Path, data_key: str | None = None) -> DASRecord:
    """Load a DAS HDF5 file into DASRecord using robust key discovery."""

    source = _as_path(path)
    with h5py.File(source, "r") as h5:
        metadata = {k: _jsonable(v) for k, v in h5.attrs.items()}
        key = data_key
        if key is None:
            key_candidates = _dataset_candidates(h5, DATA_KEYS)
            if key_candidates:
                key = key_candidates[0]
            else:
                guesses = guess_das_arrays(source)
                if not guesses:
                    raise ValueError(f"No plausible numeric DAS array found in {source}")
                key = guesses[0]["path"].lstrip("/")
        data = np.asarray(h5[key][()], dtype=np.float32)
        if data.ndim > 2:
            data = data.reshape(data.shape[0], -1)
        if data.shape[0] < data.shape[1]:
            data = data.T

        time = _read_first(h5, _dataset_candidates(h5, TIME_KEYS))
        distance = _read_first(h5, _dataset_candidates(h5, DISTANCE_KEYS))
        labels = _read_first(h5, _dataset_candidates(h5, LABEL_KEYS))

        fs = _infer_fs(time, metadata)
        if time is None:
            time = np.arange(data.shape[0], dtype=np.float64) / fs
        else:
            time = np.asarray(time).reshape(-1)
            if len(time) != data.shape[0]:
                time = np.arange(data.shape[0], dtype=np.float64) / fs
        if distance is None:
            distance = np.arange(data.shape[1], dtype=np.float64)
        else:
            distance = np.asarray(distance).reshape(-1)
            if len(distance) != data.shape[1]:
                distance = np.arange(data.shape[1], dtype=np.float64)
        if labels is not None:
            labels = np.asarray(labels).reshape(-1)
            if len(labels) != data.shape[0]:
                labels = None

        return DASRecord(data=data, time=time, distance=distance, fs=fs, labels=labels, metadata=metadata, source_path=source)


def _infer_fs(time: np.ndarray | None, metadata: dict[str, Any]) -> float:
    for key in ("sampling_rate_hz", "fs", "sample_rate", "SamplingFrequency[Hz]"):
        if key in metadata:
            try:
                return float(metadata[key])
            except (TypeError, ValueError):
                pass
    if time is not None:
        arr = np.asarray(time, dtype=float).reshape(-1)
        if len(arr) > 2:
            dt = np.nanmedian(np.diff(arr))
            if np.isfinite(dt) and dt > 0:
                return float(1.0 / dt)
    return 1.0


def load_miniseed(path: str | Path) -> DASRecord:
    """Load a MiniSEED file with ObsPy, stacking traces as channels."""

    try:
        from obspy import read
    except ImportError as exc:
        raise ImportError("ObsPy is required to read MiniSEED files.") from exc
    stream = read(str(_as_path(path)))
    if not stream:
        raise ValueError(f"No traces found in MiniSEED file: {path}")
    min_n = min(len(tr.data) for tr in stream)
    data = np.column_stack([tr.data[:min_n] for tr in stream]).astype(np.float32)
    fs = float(stream[0].stats.sampling_rate)
    time = np.arange(min_n) / fs
    distance = np.arange(len(stream), dtype=float)
    metadata = {"format": "MiniSEED", "n_traces": len(stream), "stats": [dict(tr.stats) for tr in stream[:5]]}
    return DASRecord(data=data, time=time, distance=distance, fs=fs, metadata=metadata, source_path=_as_path(path))


def load_das(path: str | Path, data_key: str | None = None) -> DASRecord:
    suffix = Path(path).suffix.lower()
    if suffix in {".mseed", ".miniseed", ".msd"}:
        return load_miniseed(path)
    return load_hdf5_das(path, data_key=data_key)


@app.command("inspect")
def inspect_cli(path: Path = typer.Option(..., "--path", "-p")) -> None:
    print_hdf5_inventory(path)
    print("\nCandidate DAS arrays:")
    for candidate in guess_das_arrays(path):
        print(candidate)


if __name__ == "__main__":
    app()
