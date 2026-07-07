from __future__ import annotations

from datetime import timedelta
import re
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml

from das_geohazard.hollin_hill import open_section

app = typer.Typer()


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for phase in config["phase_definitions"]:
        phase["start"] = pd.Timestamp(phase["start"])
        phase["end"] = pd.Timestamp(phase["end"])
    for event in config["critical_events"].values():
        event["time"] = pd.Timestamp(event["time"])
    return config


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", value.strip().lower()).strip("_")


def _phase_slice(df: pd.DataFrame, time_col: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df[time_col] >= start) & (df[time_col] < end)].copy()


def _plot_waterfall(
    ax: plt.Axes,
    raw_dir: Path,
    section: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_time_pixels: int,
) -> None:
    da = open_section(section, kind="srate", raw_dir=raw_dir)
    subset = da.sel(time=slice(start.to_datetime64(), end.to_datetime64()))
    if subset.sizes["time"] == 0:
        da.close()
        ax.text(0.5, 0.5, f"No section {section} DAS samples", ha="center", va="center")
        return
    step = max(1, int(np.ceil(subset.sizes["time"] / max_time_pixels)))
    sampled = subset.isel(time=slice(None, None, step))
    arr = sampled.values
    times = pd.to_datetime(sampled["time"].values)
    channels = sampled["channels"].values
    da.close()

    vmax = np.nanpercentile(np.abs(arr), 99)
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    extent = [
        mdates.date2num(times[0].to_pydatetime()),
        mdates.date2num(times[-1].to_pydatetime()),
        float(channels[0]),
        float(channels[-1]),
    ]
    im = ax.imshow(
        arr.T,
        aspect="auto",
        origin="lower",
        cmap="seismic",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
        interpolation="nearest",
    )
    ax.set_ylabel(f"s{section}\nchannel")
    ax.xaxis_date()
    return im


def _phase_summary_row(
    phase: dict[str, Any],
    features: pd.DataFrame,
    risk: pd.DataFrame,
) -> dict[str, Any]:
    start = phase["start"]
    end = phase["end"]
    phase_features = _phase_slice(features, "window_end", start, end)
    phase_risk = _phase_slice(risk, "window_end", start, end)
    duration_hours = (end - start).total_seconds() / 3600.0
    return {
        "phase": phase["name"],
        "role": phase.get("role", ""),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "duration_hours": duration_hours,
        "basis": phase.get("basis", ""),
        "n_feature_windows": int(len(phase_features)),
        "mean_rms": float(phase_features["rms"].mean()) if not phase_features.empty else np.nan,
        "max_rms": float(phase_features["rms"].max()) if not phase_features.empty else np.nan,
        "p95_abs_median": float(phase_features["p95_abs"].median()) if not phase_features.empty else np.nan,
        "p95_abs_max": float(phase_features["p95_abs"].max()) if not phase_features.empty else np.nan,
        "rain_6h_max": float(phase_features["rain_6h_mm"].max()) if not phase_features.empty else np.nan,
        "rain_24h_max": float(phase_features["rain_24h_mm"].max()) if not phase_features.empty else np.nan,
        "saa_eastern_max": float(phase_features["saa_relative_max_displacement_eastern"].max())
        if not phase_features.empty
        else np.nan,
        "saa_western_max": float(phase_features["saa_relative_max_displacement_western"].max())
        if not phase_features.empty
        else np.nan,
        "risk_score_max": float(phase_risk["risk_score"].max()) if not phase_risk.empty else np.nan,
        "risk_score_mean": float(phase_risk["risk_score"].mean()) if not phase_risk.empty else np.nan,
        "time_under_watch_or_warning_hours": float(phase_risk["state"].isin(["watch", "warning"]).sum() * 30.0 / 3600.0)
        if not phase_risk.empty
        else np.nan,
        "time_under_warning_hours": float((phase_risk["state"] == "warning").sum() * 30.0 / 3600.0)
        if not phase_risk.empty
        else np.nan,
    }


def _plot_phase_evidence(
    phase: dict[str, Any],
    raw_dir: Path,
    features: pd.DataFrame,
    risk: pd.DataFrame,
    sections: list[int],
    events: dict[str, Any],
    output: Path,
    padding_minutes: float,
    max_time_pixels: int,
) -> None:
    start = phase["start"]
    end = phase["end"]
    padded_start = start - timedelta(minutes=float(padding_minutes))
    padded_end = end + timedelta(minutes=float(padding_minutes))
    fig_rows = len(sections) + 3
    fig, axes = plt.subplots(
        fig_rows,
        1,
        figsize=(13, 2.0 * fig_rows + 1.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4] * len(sections) + [1.0, 1.0, 1.0]},
    )
    if fig_rows == 1:
        axes = [axes]

    image = None
    for idx, section in enumerate(sections):
        image = _plot_waterfall(axes[idx], raw_dir, section, padded_start, padded_end, max_time_pixels)
        axes[idx].axvspan(start, end, color="#fef3c7", alpha=0.25, linewidth=0)

    phase_features = _phase_slice(features, "window_end", padded_start, padded_end)
    phase_risk = _phase_slice(risk, "window_end", padded_start, padded_end)
    metric_ax = axes[len(sections)]
    if not phase_risk.empty:
        metric_ax.plot(phase_risk["window_end"], phase_risk["risk_score"], color="#7f1d1d", linewidth=1.0, label="risk")
        metric_ax.fill_between(
            phase_risk["window_end"],
            0,
            phase_risk["risk_score"],
            color="#7f1d1d",
            alpha=0.12,
        )
    metric_ax.set_ylabel("risk")
    metric_ax.legend(loc="upper left", fontsize=8)

    rain_ax = axes[len(sections) + 1]
    if not phase_features.empty:
        rain_by_time = phase_features.groupby("window_end", as_index=False)["rain_6h_mm"].max()
        rain_ax.bar(rain_by_time["window_end"], rain_by_time["rain_6h_mm"], width=0.015, color="#2563eb")
    rain_ax.set_ylabel("rain 6h\nmm")

    saa_ax = axes[len(sections) + 2]
    if not phase_features.empty:
        saa_by_time = phase_features.groupby("window_end", as_index=False).agg(
            eastern=("saa_relative_max_displacement_eastern", "max"),
            western=("saa_relative_max_displacement_western", "max"),
        )
        saa_ax.plot(saa_by_time["window_end"], saa_by_time["eastern"], label="eastern", linewidth=1)
        saa_ax.plot(saa_by_time["window_end"], saa_by_time["western"], label="western", linewidth=1)
    saa_ax.set_ylabel("SAA rel.\ndisp.")
    saa_ax.legend(loc="upper left", fontsize=8)

    for ax in axes:
        ax.axvspan(start, end, color="#fef3c7", alpha=0.25, linewidth=0)
        for event_name, event in events.items():
            event_time = event["time"]
            if padded_start <= event_time <= padded_end:
                ax.axvline(event_time, color="#111827", linestyle=":", linewidth=1)
                if ax is axes[0]:
                    ax.text(
                        event_time,
                        ax.get_ylim()[1],
                        event_name.replace("_", "\n"),
                        ha="center",
                        va="top",
                        fontsize=7,
                    )
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Time")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    title = f"Hollin Hill Phase Evidence: {phase['name']} ({phase.get('role', '')})"
    fig.suptitle(title)
    fig.subplots_adjust(right=0.88, top=0.92, bottom=0.08, hspace=0.18)
    if image is not None:
        cax = fig.add_axes([0.90, 0.58, 0.015, 0.28])
        fig.colorbar(image, cax=cax, label="strain-rate (s^-1)")
    fig.autofmt_xdate()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _write_review_note(output: Path, summary: pd.DataFrame, config: dict[str, Any], figure_paths: list[Path]) -> None:
    lines = [
        "# Hollin Hill Phase Label Evidence Review",
        "",
        "This file is an inspection checklist for refining `configs/hollin_hill_event_phases.yaml`.",
        "The current phase labels are approximate literature-derived labels. Use the generated figures",
        "to decide whether each boundary should be kept, shifted, split, or merged.",
        "",
    ]
    review_status = config.get("review_status")
    if review_status:
        lines.extend(
            [
                "## Review Status",
                "",
                f"- status: `{review_status.get('status', 'unknown')}`",
                f"- reviewed_by: `{review_status.get('reviewed_by', 'unknown')}`",
                f"- reviewed_on: `{review_status.get('reviewed_on', 'unknown')}`",
                f"- note: {review_status.get('note', '').strip()}",
                "",
            ]
        )
    lines.extend(["## Current Anchors", ""])
    for name, event in config["critical_events"].items():
        lines.append(f"- `{name}`: `{event['time'].isoformat()}` - {event.get('description', '')}")
    lines.extend(["", "## Phase Summary", ""])
    for row in summary.itertuples(index=False):
        lines.append(
            f"- `{row.phase}`: `{row.start}` to `{row.end}`, "
            f"risk max `{row.risk_score_max:.2f}`, rain 6h max `{row.rain_6h_max:.2f}`, "
            f"SAA east max `{row.saa_eastern_max:.2f}`"
        )
    lines.extend(["", "## Figures To Inspect", ""])
    for path in figure_paths:
        lines.append(f"- `{path.as_posix()}`")
    lines.extend(
        [
            "",
            "## Decisions Needed",
            "",
            "- Does `rainfall_loading` end at the first sustained DAS/SAA change, or should it extend later?",
            "- Does `head_scarp_initiation` need a narrower onset interval?",
            "- Does `rupture_triggering` begin at the first strong DAS risk rise or at the literature anchor?",
            "- Should `retrogression_and_peak_deformation` extend beyond 15:00 based on SAA/DAS evidence?",
            "- Which phases should be positive labels for ML: early deformation only, active movement only, or both?",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


@app.command()
def main(
    raw_dir: Path = typer.Option(Path("data/raw/hollin_hill"), "--raw-dir"),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    features: Path = typer.Option(Path("data/processed/hollin_hill/window_features_60s.csv"), "--features"),
    risk_timeline: Path = typer.Option(
        Path("reports/metrics/hollin_hill_baseline_risk_timeline.csv"),
        "--risk-timeline",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_phase_evidence_summary.csv"),
        "--summary-output",
    ),
    figure_dir: Path = typer.Option(Path("reports/figures/hollin_hill_phase_evidence"), "--figure-dir"),
    review_note: Path = typer.Option(Path("docs/hollin_hill_phase_label_review.md"), "--review-note"),
    sections: str = typer.Option("1,6", "--sections"),
    padding_minutes: float = typer.Option(90.0, "--padding-minutes"),
    max_time_pixels: int = typer.Option(1400, "--max-time-pixels"),
) -> None:
    config = _load_config(phase_config)
    section_ids = [int(part.strip()) for part in sections.split(",") if part.strip()]
    feature_df = pd.read_csv(features, parse_dates=["window_start", "window_end"])
    if "valid_fraction" in feature_df.columns:
        feature_df = feature_df[feature_df["valid_fraction"] >= 0.5].copy()
    risk_df = pd.read_csv(risk_timeline, parse_dates=["window_end"]).sort_values("window_end")

    rows = []
    figure_paths = []
    for phase in config["phase_definitions"]:
        rows.append(_phase_summary_row(phase, feature_df, risk_df))
        output = figure_dir / f"{_safe_name(phase['name'])}.png"
        _plot_phase_evidence(
            phase,
            raw_dir=raw_dir,
            features=feature_df,
            risk=risk_df,
            sections=section_ids,
            events=config["critical_events"],
            output=output,
            padding_minutes=padding_minutes,
            max_time_pixels=max_time_pixels,
        )
        figure_paths.append(output)
        print(f"Wrote phase figure: {output}")

    summary = pd.DataFrame(rows)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_output, index=False)
    _write_review_note(review_note, summary, config, figure_paths)

    print(f"Wrote phase evidence summary: {summary_output}")
    print(f"Wrote phase review note: {review_note}")
    print(summary[["phase", "duration_hours", "risk_score_max", "rain_6h_max", "saa_eastern_max", "time_under_warning_hours"]].to_string(index=False))


if __name__ == "__main__":
    app()
