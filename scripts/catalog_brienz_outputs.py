from __future__ import annotations

import csv
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from numpy.lib import format as np_format

app = typer.Typer()


def _read_npy_header(handle, version: tuple[int, int]) -> tuple[tuple[int, ...], bool, np.dtype]:
    if version == (1, 0):
        return np_format.read_array_header_1_0(handle)
    if version in {(2, 0), (3, 0)}:
        return np_format.read_array_header_2_0(handle)
    raise ValueError(f"Unsupported NumPy .npy format version: {version}")


def _npy_header(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        version = np_format.read_magic(handle)
        shape, fortran_order, dtype = _read_npy_header(handle, version)
    return {
        "shape": "x".join(str(value) for value in shape),
        "dtype": str(dtype),
        "fortran_order": bool(fortran_order),
    }


def _npz_member_header(path: Path, member: str) -> dict[str, object]:
    with zipfile.ZipFile(path) as archive:
        with archive.open(f"{member}.npy") as handle:
            version = np_format.read_magic(handle)
            shape, fortran_order, dtype = _read_npy_header(handle, version)
    return {
        "shape": "x".join(str(value) for value in shape),
        "dtype": str(dtype),
        "fortran_order": bool(fortran_order),
    }


def _class_counts(values: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(unique, counts)}


def _csv_head(path: Path, n: int = 5) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return [row for _, row in zip(range(n), reader)]


def _artifact_row(path: Path, kind: str, root: Path, extra: dict[str, object] | None = None) -> dict[str, object]:
    row = {
        "kind": kind,
        "relative_path": str(path.relative_to(root)).replace("\\", "/"),
        "filename": path.name,
        "suffix": path.suffix.lower().lstrip(".") or "none",
        "size_bytes": path.stat().st_size,
        "size_mb": round(path.stat().st_size / 1024**2, 3),
    }
    if extra:
        row.update(extra)
    return row


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/albula_rhonegletscher"), "--raw-dir"),
    catalog_output: Path = typer.Option(
        Path("data/processed/brienz_envidat/output_artifact_catalog.csv"),
        "--catalog-output",
    ),
    summary_output: Path = typer.Option(
        Path("data/processed/brienz_envidat/brienz_output_summary.json"),
        "--summary-output",
    ),
) -> None:
    labels_csv = raw_dir / "data/output/labels/labels.csv"
    labelled_npz = raw_dir / "data/output/labels/labelled_features_15views.npz"
    class_path = raw_dir / "data/output/classification_results/result_class.npy"
    prob_path = raw_dir / "data/output/classification_results/result_prob.npy"
    stalta_path = raw_dir / "data/output/classification_results/stalta_detection.csv"
    radar_dir = raw_dir / "data/input/radar"
    rms_dir = raw_dir / "data/output/noise_rms_level"
    models_dir = raw_dir / "data/output/models"

    required = [labels_csv, labelled_npz, class_path, prob_path, stalta_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required Brienz output artifacts: {missing}")

    labels = pd.read_csv(labels_csv, parse_dates=["time"])
    npz_labels = np.load(labelled_npz, allow_pickle=False)["labels"]
    result_class = np.load(class_path, allow_pickle=False)
    result_prob_header = _npy_header(prob_path)
    stalta = pd.read_csv(stalta_path)

    rows = [
        _artifact_row(
            labels_csv,
            "manual_label_index",
            raw_dir,
            {
                "rows": int(len(labels)),
                "time_start": labels["time"].min().isoformat(),
                "time_end": labels["time"].max().isoformat(),
            },
        ),
        _artifact_row(
            labelled_npz,
            "labelled_feature_package",
            raw_dir,
            {
                "features_shape": _npz_member_header(labelled_npz, "features")["shape"],
                "features_dtype": _npz_member_header(labelled_npz, "features")["dtype"],
                "labels_shape": _npz_member_header(labelled_npz, "labels")["shape"],
                "labels_dtype": _npz_member_header(labelled_npz, "labels")["dtype"],
            },
        ),
        _artifact_row(
            class_path,
            "published_class_prediction",
            raw_dir,
            {
                "shape": _npy_header(class_path)["shape"],
                "dtype": _npy_header(class_path)["dtype"],
            },
        ),
        _artifact_row(
            prob_path,
            "published_class_probability",
            raw_dir,
            {
                "shape": result_prob_header["shape"],
                "dtype": result_prob_header["dtype"],
            },
        ),
        _artifact_row(stalta_path, "stalta_detection_metrics", raw_dir, {"rows": int(len(stalta))}),
    ]

    for path in sorted(radar_dir.glob("*")):
        if path.suffix.lower() == ".npy":
            rows.append(_artifact_row(path, "radar_numpy", raw_dir, _npy_header(path)))
        elif path.suffix.lower() == ".csv":
            rows.append(_artifact_row(path, "radar_csv", raw_dir, {"sample_rows": json.dumps(_csv_head(path, 3))}))

    for path in sorted(models_dir.glob("*")):
        rows.append(_artifact_row(path, "published_model", raw_dir))

    for path in sorted(rms_dir.glob("*.csv")):
        rows.append(_artifact_row(path, "noise_rms_channel_csv", raw_dir))

    catalog = pd.DataFrame(rows)
    catalog_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(catalog_output, index=False)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_identity_inferred": "Brienz EnviDat rock-slope DAS package from envidat.541",
        "storage_folder": str(raw_dir),
        "downloaded_output_files": int(len(catalog)),
        "manual_labels": {
            "rows": int(len(labels)),
            "time_start": labels["time"].min().isoformat(),
            "time_end": labels["time"].max().isoformat(),
            "label_counts": {str(key): int(value) for key, value in labels["label"].value_counts().sort_index().items()},
        },
        "labelled_feature_package": {
            "features_shape": _npz_member_header(labelled_npz, "features")["shape"],
            "features_dtype": _npz_member_header(labelled_npz, "features")["dtype"],
            "labels_shape": _npz_member_header(labelled_npz, "labels")["shape"],
            "labels_dtype": _npz_member_header(labelled_npz, "labels")["dtype"],
            "label_counts": _class_counts(npz_labels),
        },
        "published_classifier_outputs": {
            "class_prediction_shape": _npy_header(class_path)["shape"],
            "class_prediction_counts": _class_counts(result_class),
            "probability_shape": result_prob_header["shape"],
            "probability_dtype": result_prob_header["dtype"],
        },
        "stalta_detection": {
            "rows": int(len(stalta)),
            "columns": list(stalta.columns),
        },
        "radar_files": int(len(list(radar_dir.glob("*")))),
        "noise_rms_files": int(len(list(rms_dir.glob("*.csv")))),
        "published_model_files": int(len(list(models_dir.glob("*")))),
        "class_semantics_status": (
            "The downloaded README, notebook, and source label the four categories as C0-C3 "
            "but do not define human-readable class names. Treat labels as dataset-native "
            "classes until the EnviDat paper/metadata defines them."
        ),
        "not_downloaded_yet": [
            "data/input/input_pixelate/*.h5",
            "data/output/feature_set/feature_set_p*.npy",
        ],
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote Brienz output artifact catalog: {catalog_output}")
    print(f"Wrote Brienz output summary: {summary_output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
