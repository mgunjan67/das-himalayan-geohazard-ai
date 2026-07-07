from __future__ import annotations

from pathlib import Path

import typer

from das_geohazard.hollin_hill import (
    rainfall_timeseries,
    saa_movement_timeseries,
    summarize_sections,
    write_metadata,
)

app = typer.Typer()


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/hollin_hill"), "--raw-dir"),
    output_dir: Path = typer.Option(Path("data/processed/hollin_hill"), "--output-dir"),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    section_summary = summarize_sections(raw_dir=raw_dir, kind="srate")
    rainfall = rainfall_timeseries(raw_dir=raw_dir)
    saa = saa_movement_timeseries(raw_dir=raw_dir)

    section_summary.to_csv(output_dir / "section_summary.csv", index=False)
    rainfall.to_csv(output_dir / "rainfall_timeseries.csv", index=False)
    saa.to_csv(output_dir / "saa_movement_timeseries.csv", index=False)
    write_metadata(output_dir / "hollin_hill_metadata.json", raw_dir=raw_dir)

    print(f"Wrote section summary: {output_dir / 'section_summary.csv'}")
    print(f"Wrote rainfall series: {output_dir / 'rainfall_timeseries.csv'}")
    print(f"Wrote SAA movement series: {output_dir / 'saa_movement_timeseries.csv'}")
    print(f"Wrote metadata: {output_dir / 'hollin_hill_metadata.json'}")


if __name__ == "__main__":
    app()
