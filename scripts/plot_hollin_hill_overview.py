from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from das_geohazard.hollin_hill import open_section, rainfall_timeseries, saa_relative_movement_between

app = typer.Typer()


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/hollin_hill"), "--raw-dir"),
    section: int = typer.Option(1, "--section"),
    output: Path = typer.Option(Path("reports/figures/hollin_hill_overview.png"), "--output"),
    max_time_pixels: int = typer.Option(1800, "--max-time-pixels"),
) -> None:
    da = open_section(section, kind="srate", raw_dir=raw_dir)
    step = max(1, int(np.ceil(da.sizes["time"] / max_time_pixels)))
    sampled = da.isel(time=slice(None, None, step))
    arr = sampled.values
    times = pd.to_datetime(sampled["time"].values)
    channels = sampled["channels"].values
    start_time = pd.Timestamp(da["time"].values[0])
    end_time = pd.Timestamp(da["time"].values[-1])
    da.close()

    rainfall = rainfall_timeseries(raw_dir=raw_dir)
    rainfall = rainfall[(rainfall["timestamp"] >= start_time) & (rainfall["timestamp"] <= end_time)]

    saa = saa_relative_movement_between(start_time, end_time, raw_dir=raw_dir)

    vmax = np.nanpercentile(np.abs(arr), 99)
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(13, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1.2, 1.4]},
    )
    im = axes[0].imshow(
        arr.T,
        aspect="auto",
        origin="lower",
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        extent=[times[0].to_pydatetime(), times[-1].to_pydatetime(), channels[0], channels[-1]],
    )
    axes[0].set_title(f"Hollin Hill DAS strain-rate overview, section {section}")
    axes[0].set_ylabel("DAS channel")
    fig.colorbar(im, ax=axes[0], label="strain-rate (s^-1)")

    axes[1].bar(
        rainfall["timestamp"],
        rainfall["rainfall_mm_30min"],
        width=0.015,
        color="#3274a1",
        align="center",
    )
    axes[1].set_ylabel("rainfall\nmm/30 min")

    for lobe, group in saa.groupby("lobe"):
        axes[2].plot(
            group["timestamp"],
            group["relative_max_displacement"],
            linewidth=1.2,
            label=f"{lobe} max",
        )
    axes[2].set_ylabel("SAA relative\ndisp.")
    axes[2].set_xlabel("Time")
    axes[2].legend(loc="upper left", ncols=2)

    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"Wrote overview figure: {output}")


if __name__ == "__main__":
    app()
