from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
import typer
from tqdm import tqdm

app = typer.Typer()


@dataclass
class UrlRecord:
    url: str
    dataset_id: str
    relative_path: Path
    filename: str
    suffix: str
    inferred_site: str
    inferred_timestamp: str | None
    content_length: int | None = None
    status_code: int | None = None
    error: str | None = None


INVALID_WINDOWS_CHARS = '<>:"|?*'


def _safe_path_part(part: str) -> str:
    """Make URL path segments usable as local filenames on Windows."""
    safe = "".join("-" if char in INVALID_WINDOWS_CHARS else char for char in part)
    safe = safe.rstrip(" .")
    return safe or "_"


def _read_urls(path: Path) -> list[str]:
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            urls.append(stripped)
    if not urls:
        raise ValueError(f"No URLs found in {path}")
    return urls


def _infer_record(url: str) -> UrlRecord:
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    try:
        doi_idx = parts.index("doi")
        dataset_id = parts[doi_idx + 1]
        relative = Path(*(_safe_path_part(part) for part in parts[doi_idx + 2 :]))
    except (ValueError, IndexError):
        dataset_id = "unknown"
        relative = Path(_safe_path_part(Path(parsed.path).name))
    filename = relative.name
    suffix = Path(filename).suffix.lower().lstrip(".") or "none"
    tokens = filename.split("_")
    inferred_site = tokens[0] if tokens else "unknown"
    inferred_timestamp = None
    for token in tokens:
        if len(token) == 8 and token.isdigit():
            inferred_timestamp = token
            break
    return UrlRecord(
        url=url,
        dataset_id=dataset_id,
        relative_path=relative,
        filename=filename,
        suffix=suffix,
        inferred_site=inferred_site,
        inferred_timestamp=inferred_timestamp,
    )


def _head(record: UrlRecord, timeout: float) -> UrlRecord:
    try:
        response = requests.head(record.url, allow_redirects=True, timeout=timeout)
        record.status_code = int(response.status_code)
        if response.ok:
            length = response.headers.get("content-length")
            record.content_length = int(length) if length else None
        else:
            record.error = f"HEAD failed with HTTP {response.status_code}"
    except Exception as exc:
        record.error = str(exc)
    return record


def _write_catalog(records: list[UrlRecord], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "url",
                "dataset_id",
                "relative_path",
                "filename",
                "suffix",
                "inferred_site",
                "inferred_timestamp",
                "status_code",
                "content_length",
                "content_length_mb",
                "error",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "url": record.url,
                    "dataset_id": record.dataset_id,
                    "relative_path": str(record.relative_path).replace("\\", "/"),
                    "filename": record.filename,
                    "suffix": record.suffix,
                    "inferred_site": record.inferred_site,
                    "inferred_timestamp": record.inferred_timestamp or "",
                    "status_code": record.status_code or "",
                    "content_length": record.content_length or "",
                    "content_length_mb": ""
                    if record.content_length is None
                    else round(record.content_length / 1024**2, 3),
                    "error": record.error or "",
                }
            )


def _summary(records: list[UrlRecord], downloaded: list[Path], output: Path, max_gb: float) -> None:
    known_bytes = sum(record.content_length or 0 for record in records)
    by_suffix: dict[str, int] = {}
    by_site: dict[str, int] = {}
    for record in records:
        by_suffix[record.suffix] = by_suffix.get(record.suffix, 0) + 1
        by_site[record.inferred_site] = by_site.get(record.inferred_site, 0) + 1
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_urls": len(records),
        "known_total_bytes": known_bytes,
        "known_total_gb": known_bytes / 1024**3,
        "max_gb": max_gb,
        "by_suffix": by_suffix,
        "by_inferred_site": by_site,
        "downloaded_files": [str(path) for path in downloaded],
        "note": (
            "Dataset identity is inferred from URLs. Confirm metadata before using this "
            "as an external validation dataset."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _split_filter_terms(value: str) -> list[str]:
    return [term.strip().lower().replace("\\", "/") for term in value.split(",") if term.strip()]


def _download_once(record: UrlRecord, output: Path, timeout: float) -> int:
    tmp = output.with_suffix(output.suffix + ".part")
    existing = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else None
    with requests.get(record.url, stream=True, timeout=timeout, headers=headers) as response:
        if existing > 0 and response.status_code == 200:
            existing = 0
        response.raise_for_status()
        response_length = int(response.headers.get("content-length") or 0)
        if response.status_code == 206:
            total = existing + response_length
            mode = "ab"
        else:
            total = response_length or record.content_length or 0
            mode = "wb"
        with tmp.open(mode) as handle, tqdm(
            total=total or None,
            initial=existing,
            unit="B",
            unit_scale=True,
            desc=output.name,
        ) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    bar.update(len(chunk))
    return tmp.stat().st_size


def _download(record: UrlRecord, root: Path, force: bool, timeout: float, retries: int) -> Path:
    output = root / record.relative_path
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = record.content_length
    if output.exists() and not force:
        if expected is None or output.stat().st_size == expected:
            return output
    tmp = output.with_suffix(output.suffix + ".part")
    if force and tmp.exists():
        tmp.unlink()
    last_error: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            size = _download_once(record, output, timeout=timeout)
            if expected is None or size == expected:
                tmp.replace(output)
                return output
            raise IOError(f"Downloaded {size} bytes, expected {expected} bytes.")
        except Exception as exc:
            last_error = exc
            if attempt > retries:
                break
            typer.echo(f"Retrying {record.filename} after error: {exc}")
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed to download {record.url}: {last_error}")
    return output


@app.command()
def main(
    url_list: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/envidatS3paths.txt"),
        "--url-list",
    ),
    output_dir: Path = typer.Option(Path("data/raw/albula_rhonegletscher"), "--output-dir"),
    catalog_output: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/envidat_download_catalog.csv"),
        "--catalog-output",
    ),
    summary_output: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/envidat_download_summary.json"),
        "--summary-output",
    ),
    max_gb: float = typer.Option(3.0, "--max-gb", min=0.01),
    limit: int | None = typer.Option(None, "--limit", min=1),
    suffix: str = typer.Option("all", "--suffix", help="all, h5, py, yml, yaml, txt, or any file suffix"),
    path_contains: str = typer.Option(
        "",
        "--path-contains",
        help="Comma-separated substrings that must appear in the URL relative path.",
    ),
    path_excludes: str = typer.Option(
        "",
        "--path-excludes",
        help="Comma-separated substrings to exclude from the URL relative path.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
    skip_head: bool = typer.Option(False, "--skip-head"),
    force: bool = typer.Option(False, "--force"),
    timeout: float = typer.Option(60.0, "--timeout", min=1.0),
    retries: int = typer.Option(5, "--retries", min=0),
) -> None:
    urls = _read_urls(url_list)
    records = [_infer_record(url) for url in urls]
    if suffix != "all":
        wanted = suffix.lower().lstrip(".")
        records = [record for record in records if record.suffix == wanted]
    include_terms = _split_filter_terms(path_contains)
    exclude_terms = _split_filter_terms(path_excludes)
    if include_terms:
        records = [
            record
            for record in records
            if any(term in str(record.relative_path).lower().replace("\\", "/") for term in include_terms)
        ]
    if exclude_terms:
        records = [
            record
            for record in records
            if not any(term in str(record.relative_path).lower().replace("\\", "/") for term in exclude_terms)
        ]
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError("No records match the requested filters.")

    if not skip_head:
        records = [_head(record, timeout=timeout) for record in tqdm(records, desc="HEAD")]

    _write_catalog(records, catalog_output)
    known_total = sum(record.content_length or 0 for record in records)
    max_bytes = int(max_gb * 1024**3)
    if known_total > max_bytes:
        _summary(records, [], summary_output, max_gb=max_gb)
        raise ValueError(
            f"Refusing to download {known_total / 1024**3:.2f} GB because max_gb={max_gb}. "
            f"Catalog written to {catalog_output}."
        )

    downloaded: list[Path] = []
    if not dry_run:
        for record in records:
            if record.error:
                typer.echo(f"Skipping {record.url}: {record.error}")
                continue
            downloaded.append(_download(record, output_dir, force=force, timeout=timeout, retries=retries))
    _summary(records, downloaded, summary_output, max_gb=max_gb)

    typer.echo(f"Wrote catalog: {catalog_output}")
    typer.echo(f"Wrote summary: {summary_output}")
    typer.echo(f"URLs selected: {len(records)}")
    typer.echo(f"Known total size: {known_total / 1024**3:.3f} GB")
    if dry_run:
        typer.echo("Dry run only; no files downloaded.")
    else:
        typer.echo(f"Downloaded/prepared files: {len(downloaded)}")


if __name__ == "__main__":
    app()
