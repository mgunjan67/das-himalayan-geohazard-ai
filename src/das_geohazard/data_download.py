"""Dataset download and access workflows.

The downloader is intentionally conservative: it tries discoverable Figshare
links, refuses oversized downloads by default, and creates manual-access notes
instead of fabricating access to restricted or unclear datasets.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import typer
from tqdm import tqdm

from .config import load_yaml, project_root
from .synthetic import create_synthetic_das

app = typer.Typer(help="Download or prepare DAS datasets safely.")


def _manifest_path() -> Path:
    return project_root() / "data/raw/dataset_manifest.json"


def _load_manifest() -> dict[str, Any]:
    path = _manifest_path()
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"created_at": datetime.now(timezone.utc).isoformat(), "datasets": []}


def _save_manifest(manifest: dict[str, Any]) -> None:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def append_manifest(dataset: str, status: str, files: list[str], notes: str) -> None:
    manifest = _load_manifest()
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["datasets"].append({"dataset": dataset, "status": status, "files": files, "notes": notes})
    _save_manifest(manifest)


def write_manual_notes() -> Path:
    notes = project_root() / "docs/data_access_notes.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text(DATA_ACCESS_NOTES.strip() + "\n", encoding="utf-8")
    return notes


def download_file(url: str, output: Path, max_gb: float = 2.0, force: bool = False) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not force:
        return output
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        size = int(response.headers.get("content-length", 0))
        max_bytes = int(max_gb * 1024**3)
        if size and size > max_bytes:
            raise ValueError(f"Refusing to download {size / 1024**3:.2f} GB because max_gb={max_gb}.")
        with output.open("wb") as handle, tqdm(total=size or None, unit="B", unit_scale=True, desc=output.name) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    bar.update(len(chunk))
                    if output.stat().st_size > max_bytes:
                        raise ValueError(f"Download exceeded max_gb={max_gb}; partial file remains at {output}.")
    return output


def discover_figshare_files(api_url: str) -> list[dict[str, Any]]:
    response = requests.get(api_url, timeout=30)
    response.raise_for_status()
    article = response.json()
    files = article.get("files", [])
    return [
        {
            "name": f.get("name"),
            "size": f.get("size"),
            "download_url": f.get("download_url"),
            "id": f.get("id"),
        }
        for f in files
        if f.get("download_url")
    ]


def download_figshare_event(max_gb: float = 2.0, force: bool = False) -> list[Path]:
    cfg = load_yaml("configs/datasets.yaml")["datasets"]["figshare_event"]
    output_dir = project_root() / cfg["local_raw_path"]
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        files = discover_figshare_files(cfg["api_url"])
        if not files:
            raise RuntimeError("Figshare API returned no direct file links.")
        downloaded: list[Path] = []
        budget = int(max_gb * 1024**3)
        used = 0
        for info in files:
            size = int(info.get("size") or 0)
            if size and used + size > budget:
                continue
            path = download_file(info["download_url"], output_dir / info["name"], max_gb=max_gb, force=force)
            downloaded.append(path)
            used += path.stat().st_size
        if not downloaded:
            raise RuntimeError("All Figshare files exceeded the configured max_gb budget.")
        append_manifest("figshare_event", "downloaded", [str(p) for p in downloaded], "Downloaded via Figshare API.")
        return downloaded
    except Exception as exc:
        notes = write_manual_notes()
        append_manifest("figshare_event", "manual_required", [], f"Automatic download failed: {exc}. See {notes}.")
        typer.echo(f"Figshare automatic download was not completed: {exc}")
        typer.echo(f"Manual access notes written to {notes}")
        return []


def prepare_manual_dataset(dataset: str) -> Path:
    cfg = load_yaml("configs/datasets.yaml")["datasets"][dataset]
    folder = project_root() / cfg["local_raw_path"]
    folder.mkdir(parents=True, exist_ok=True)
    notes = write_manual_notes()
    append_manifest(dataset, "manual_required", [str(folder)], f"Place files in {folder}. See {notes}.")
    return folder


def download_dataset(dataset: str, max_gb: float = 2.0, force: bool = False) -> list[Path]:
    if dataset == "figshare_event":
        return download_figshare_event(max_gb=max_gb, force=force)
    if dataset == "synthetic":
        path = create_synthetic_das()
        append_manifest("synthetic", "generated", [str(path)], "Synthetic testing dataset generated locally.")
        return [path]
    if dataset in {"pubdas_sample", "hollin_hill_manual", "albula_rhonegletscher_manual"}:
        return [prepare_manual_dataset(dataset)]
    raise ValueError(f"Unknown dataset: {dataset}")


@app.command("download")
def cli_download(
    dataset: str = typer.Option("figshare_event", "--dataset"),
    max_gb: float = typer.Option(2.0, "--max-gb"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    try:
        outputs = download_dataset(dataset, max_gb=max_gb, force=force)
        if outputs:
            typer.echo("Prepared files/folders:")
            for path in outputs:
                typer.echo(f"  {path}")
        else:
            typer.echo("No files downloaded. See docs/data_access_notes.md for manual steps.")
    except Exception as exc:
        typer.echo(f"Dataset workflow failed with an actionable error: {exc}")
        raise typer.Exit(code=1)


DATA_ACCESS_NOTES = """
# Data Access Notes

This project never fabricates dataset access. If automatic download is unavailable
or a dataset is too large for the configured budget, use the manual workflows below.

## Figshare Event Classification DAS Dataset

- Article: https://springernature.figshare.com/articles/dataset/Comprehensive_Dataset_for_Event_Classification_Using_Distributed_Acoustic_Sensing_DAS_Systems/27004732
- Paper: https://www.nature.com/articles/s41597-025-05088-4
- Default local folder: `data/raw/figshare_event/`

Run `python scripts/download_data.py --dataset figshare_event --max-gb 2`.
The script queries `https://api.figshare.com/v2/articles/27004732` and downloads
direct file links that fit within the size budget. If files are not discoverable
or are too large, download a small labeled subset manually and place it in the
folder above.

## PubDAS

- Paper: https://pubs.geoscienceworld.org/ssa/srl/article/94/2A/983/619682/PubDAS-A-PUBlic-Distributed-Acoustic-Sensing
- IRIS/FDSN: https://ds.iris.edu/mda/
- Globus: https://app.globus.org/file-manager?origin_id=706e304c-5def-11ec-9b5c-f9dfb1abb183&origin_path=%2F

PubDAS is large. Do not mirror the full repository. Choose a station, event time,
and short duration, and keep downloads under `--max-gb` (default 2 GB). Place
small subsets under `data/raw/pubdas/`.

## Hollin Hill Landslide DAS

- Reference: https://www.nature.com/articles/s41467-024-50604-6
- Local folder: `data/raw/hollin_hill/`

Use this project as a loader and analysis pipeline once OptaSense/HDF5-style files
are obtained through the appropriate access process.

## Albula River / Rhonegletscher DAS

- arXiv: https://arxiv.org/abs/2503.20681
- IOPscience: https://iopscience.iop.org/article/10.1088/3049-4753/ae375b
- Local folder: `data/raw/albula_rhonegletscher/`

Use this as the glacier runoff and cryoseismic science reference. Place requested
or manually downloaded HDF5 files under the local folder above.

## Synthetic Fallback

Run `python scripts/create_synthetic_dataset.py` to generate
`data/raw/synthetic/synthetic_das.h5`. This is synthetic software-test data only.
"""


if __name__ == "__main__":
    app()
