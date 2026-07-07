from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml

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


def _aggregate_features(features: pd.DataFrame) -> pd.DataFrame:
    return (
        features.groupby("window_end", as_index=False)
        .agg(
            rms_max=("rms", "max"),
            p95_abs_max=("p95_abs", "max"),
            p99_abs_max=("p99_abs", "max"),
            max_abs_max=("max_abs", "max"),
            temporal_diff_rms_max=("temporal_diff_rms", "max"),
            rainfall_mm_30min=("rainfall_mm_30min", "max"),
            rain_1h_mm=("rain_1h_mm", "max"),
            rain_6h_mm=("rain_6h_mm", "max"),
            rain_24h_mm=("rain_24h_mm", "max"),
            saa_eastern_max=("saa_relative_max_displacement_eastern", "max"),
            saa_western_max=("saa_relative_max_displacement_western", "max"),
        )
        .sort_values("window_end")
    )


def _robust_z(series: pd.Series, baseline: pd.Series) -> pd.Series:
    center = float(baseline.median())
    scale = float((baseline - center).abs().median() * 1.4826)
    return (series - center) / max(scale, 1e-12)


def _step_seconds(times: pd.Series) -> float:
    diffs = times.sort_values().diff().dropna().dt.total_seconds()
    if diffs.empty:
        return 30.0
    return float(diffs.median())


def _first_sustained_time(
    timeline: pd.DataFrame,
    mask: pd.Series,
    min_consecutive: int,
) -> pd.Timestamp | None:
    values = mask.fillna(False).to_numpy(dtype=bool)
    run = 0
    for idx, flag in enumerate(values):
        run = run + 1 if flag else 0
        if run >= min_consecutive:
            start_idx = idx - min_consecutive + 1
            return pd.Timestamp(timeline["window_end"].iloc[start_idx])
    return None


def _first_time(timeline: pd.DataFrame, mask: pd.Series) -> pd.Timestamp | None:
    subset = timeline[mask.fillna(False)]
    if subset.empty:
        return None
    return pd.Timestamp(subset["window_end"].iloc[0])


def _nearest_value_at(timeline: pd.DataFrame, time: pd.Timestamp, column: str) -> float:
    idx = (timeline["window_end"] - time).abs().idxmin()
    return float(timeline.loc[idx, column])


def _candidate_row(
    candidate_id: str,
    target_event: str,
    candidate_time: pd.Timestamp | None,
    config: dict[str, Any],
    evidence: str,
    interpretation: str,
    confidence: str,
) -> dict[str, object]:
    accepted_time = config["critical_events"][target_event]["time"]
    offset = np.nan
    if candidate_time is not None:
        offset = (candidate_time - accepted_time).total_seconds() / 3600.0
    return {
        "candidate_id": candidate_id,
        "target_event": target_event,
        "candidate_time": None if candidate_time is None else candidate_time.isoformat(),
        "accepted_time": accepted_time.isoformat(),
        "offset_hours_candidate_minus_accepted": offset,
        "evidence": evidence,
        "interpretation": interpretation,
        "confidence": confidence,
    }


def _build_timeline(
    features_path: Path,
    risk_timeline_path: Path,
    config: dict[str, Any],
    rolling_minutes: float,
) -> pd.DataFrame:
    features = pd.read_csv(features_path, parse_dates=["window_start", "window_end"])
    if "valid_fraction" in features.columns:
        features = features[features["valid_fraction"] >= 0.5].copy()
    feature_timeline = _aggregate_features(features)
    risk = pd.read_csv(risk_timeline_path, parse_dates=["window_end"]).sort_values("window_end")
    timeline = pd.merge_asof(
        risk.sort_values("window_end"),
        feature_timeline.sort_values("window_end"),
        on="window_end",
        direction="nearest",
        suffixes=("", "_feature"),
    )
    step_seconds = _step_seconds(timeline["window_end"])
    rolling_windows = max(1, int(round(float(rolling_minutes) * 60.0 / step_seconds)))

    rainfall_start = config["critical_events"]["rainfall_start"]["time"]
    baseline = timeline[timeline["window_end"] < rainfall_start].copy()
    if baseline.empty:
        raise ValueError("No pre-rainfall baseline rows found.")

    timeline["risk_roll_median"] = timeline["risk_score"].rolling(rolling_windows, min_periods=1).median()
    timeline["risk_roll_mean"] = timeline["risk_score"].rolling(rolling_windows, min_periods=1).mean()
    timeline["log_p95_abs_max"] = np.log10(timeline["p95_abs_max"].clip(lower=1e-18))
    timeline["p95_roll_median"] = timeline["log_p95_abs_max"].rolling(rolling_windows, min_periods=1).median()
    timeline["log_rms_max"] = np.log10(timeline["rms_max"].clip(lower=1e-18))
    timeline["rms_roll_median"] = timeline["log_rms_max"].rolling(rolling_windows, min_periods=1).median()
    timeline["risk_roll_z"] = _robust_z(timeline["risk_roll_median"], timeline.loc[baseline.index, "risk_roll_median"])
    timeline["p95_roll_z"] = _robust_z(timeline["p95_roll_median"], timeline.loc[baseline.index, "p95_roll_median"])
    timeline["rms_roll_z"] = _robust_z(timeline["rms_roll_median"], timeline.loc[baseline.index, "rms_roll_median"])

    east_at_rain = _nearest_value_at(timeline, rainfall_start, "saa_eastern_max")
    timeline["saa_eastern_since_rain"] = timeline["saa_eastern_max"] - east_at_rain
    timeline["saa_eastern_since_rain"] = timeline["saa_eastern_since_rain"].clip(lower=0.0)
    hours = timeline["window_end"].diff().dt.total_seconds() / 3600.0
    timeline["saa_eastern_velocity"] = timeline["saa_eastern_since_rain"].diff() / hours.replace(0, np.nan)
    timeline["saa_eastern_velocity"] = timeline["saa_eastern_velocity"].replace([np.inf, -np.inf], np.nan)
    return timeline


def _build_candidates(
    timeline: pd.DataFrame,
    config: dict[str, Any],
    sustained_windows: int,
) -> pd.DataFrame:
    events = config["critical_events"]
    rainfall_start = events["rainfall_start"]["time"]
    head_onset = events["approximate_head_scarp_onset"]["time"]
    rupture = events["rupture_zone_triggering"]["time"]
    peak = events["peak_rupture_zone_strain_rate"]["time"]

    jan13 = pd.Timestamp("2021-01-13T00:00:00")
    post_rain = timeline["window_end"] >= rainfall_start
    pre_rain = timeline["window_end"] < rainfall_start
    active_window = (timeline["window_end"] >= rupture) & (timeline["window_end"] <= peak + timedelta(hours=4))
    pre_rain_roll = timeline.loc[pre_rain, "risk_roll_median"]
    risk_roll_q95 = float(pre_rain_roll.quantile(0.95))
    p95_roll_q95 = float(timeline.loc[pre_rain, "p95_roll_median"].quantile(0.95))

    max_saa = float(timeline.loc[post_rain, "saa_eastern_since_rain"].max())
    saa_10 = 0.10 * max_saa
    saa_25 = 0.25 * max_saa

    candidate_rows = [
        _candidate_row(
            "observed_rainfall_onset",
            "rainfall_start",
            _first_time(timeline, (timeline["window_end"] >= jan13) & (timeline["rainfall_mm_30min"] > 0)),
            config,
            "First non-zero 30-minute rainfall value on 2021-01-13.",
            "Checks the reported noon rainfall anchor against the local rainfall table.",
            "high",
        ),
        _candidate_row(
            "rain_6h_gate_0p5mm",
            "rainfall_start",
            _first_time(timeline, (timeline["window_end"] >= jan13) & (timeline["rain_6h_mm"] >= 0.5)),
            config,
            "First timestamp with 6-hour rainfall accumulation >= 0.5 mm.",
            "Operational rainfall gate becomes active; not a deformation label by itself.",
            "high",
        ),
        _candidate_row(
            "first_persistent_watch_state",
            "approximate_head_scarp_onset",
            _first_sustained_time(
                timeline,
                post_rain & timeline["state"].isin(["watch", "warning"]),
                min_consecutive=sustained_windows,
            ),
            config,
            f"First {sustained_windows} consecutive baseline WATCH/WARNING states after rainfall start.",
            "Early warning evidence; can precede the physical head-scarp onset label.",
            "medium",
        ),
        _candidate_row(
            "first_persistent_warning_state",
            "rupture_zone_triggering",
            _first_sustained_time(
                timeline,
                post_rain & (timeline["state"] == "warning"),
                min_consecutive=sustained_windows,
            ),
            config,
            f"First {sustained_windows} consecutive baseline WARNING states after rainfall start.",
            "Operational warning evidence; should not automatically redefine rupture timing.",
            "medium",
        ),
        _candidate_row(
            "risk_rolling_q95_exceedance",
            "approximate_head_scarp_onset",
            _first_sustained_time(
                timeline,
                post_rain & (timeline["rain_6h_mm"] >= 0.5) & (timeline["risk_roll_median"] >= risk_roll_q95),
                min_consecutive=sustained_windows,
            ),
            config,
            "Rolling median baseline risk exceeds the pre-rainfall 95th percentile under rainfall gate.",
            "Data-driven sustained DAS-risk rise candidate.",
            "medium",
        ),
        _candidate_row(
            "p95_abs_rolling_q95_exceedance",
            "approximate_head_scarp_onset",
            _first_sustained_time(
                timeline,
                post_rain & (timeline["rain_6h_mm"] >= 0.5) & (timeline["p95_roll_median"] >= p95_roll_q95),
                min_consecutive=sustained_windows,
            ),
            config,
            "Rolling median log10 section-max p95 absolute strain-rate exceeds pre-rainfall 95th percentile.",
            "DAS-feature rise independent of the rainfall term in the risk score.",
            "medium",
        ),
        _candidate_row(
            "saa_eastern_10pct_since_rain",
            "approximate_head_scarp_onset",
            _first_time(timeline, post_rain & (timeline["saa_eastern_since_rain"] >= saa_10)),
            config,
            "Eastern SAA displacement reaches 10% of its post-rainfall maximum increase.",
            "Slow deformation context; coarse because SAA sampling is much lower rate than DAS.",
            "low",
        ),
        _candidate_row(
            "saa_eastern_25pct_since_rain",
            "rupture_zone_triggering",
            _first_time(timeline, post_rain & (timeline["saa_eastern_since_rain"] >= saa_25)),
            config,
            "Eastern SAA displacement reaches 25% of its post-rainfall maximum increase.",
            "Coarse displacement milestone for active movement progression.",
            "low",
        ),
    ]

    peak_risk_time = None
    if active_window.any():
        peak_risk_idx = timeline.loc[active_window, "risk_score"].idxmax()
        peak_risk_time = pd.Timestamp(timeline.loc[peak_risk_idx, "window_end"])
    candidate_rows.append(
        _candidate_row(
            "peak_baseline_risk_active_window",
            "peak_rupture_zone_strain_rate",
            peak_risk_time,
            config,
            "Maximum baseline risk score between rupture trigger and four hours after accepted peak.",
            "Peak DAS-risk timing candidate; may lag reported minimum rupture-zone strain-rate.",
            "medium",
        )
    )

    peak_saa_velocity_time = None
    velocity_window = timeline[
        (timeline["window_end"] >= rainfall_start) & (timeline["window_end"] <= peak + timedelta(hours=8))
    ]
    if not velocity_window.empty and velocity_window["saa_eastern_velocity"].notna().any():
        idx = velocity_window["saa_eastern_velocity"].idxmax()
        peak_saa_velocity_time = pd.Timestamp(timeline.loc[idx, "window_end"])
    candidate_rows.append(
        _candidate_row(
            "peak_saa_eastern_velocity",
            "peak_rupture_zone_strain_rate",
            peak_saa_velocity_time,
            config,
            "Maximum finite eastern SAA displacement velocity from rainfall start to eight hours after accepted peak.",
            "Independent slow-movement peak context; coarse and dependent on SAA sampling.",
            "low",
        )
    )
    return pd.DataFrame(candidate_rows)


def _plot_audit(
    timeline: pd.DataFrame,
    candidates: pd.DataFrame,
    config: dict[str, Any],
    output: Path,
) -> None:
    fig, axes = plt.subplots(
        5,
        1,
        figsize=(14, 12),
        sharex=False,
        gridspec_kw={"height_ratios": [1.7, 1.3, 1.2, 1.2, 1.4]},
    )
    phase_colors = {
        "background": "#f8fafc",
        "rainfall_loading": "#dbeafe",
        "head_scarp_initiation": "#fef3c7",
        "rupture_triggering": "#fed7aa",
        "retrogression_and_peak_deformation": "#fecaca",
        "post_peak_stabilization": "#dcfce7",
    }
    time_axes = axes[:4]
    for ax in time_axes:
        for phase in config["phase_definitions"]:
            ax.axvspan(
                phase["start"],
                phase["end"],
                color=phase_colors.get(phase["name"], "#e5e7eb"),
                alpha=0.35,
                linewidth=0,
            )
        for event_name, event in config["critical_events"].items():
            ax.axvline(event["time"], color="#111827", linestyle=":", linewidth=0.9, alpha=0.85)
        for row in candidates.dropna(subset=["candidate_time"]).itertuples(index=False):
            ax.axvline(pd.Timestamp(row.candidate_time), color="#7c3aed", linewidth=0.7, alpha=0.35)
        ax.grid(True, alpha=0.25)

    axes[0].plot(timeline["window_end"], timeline["risk_score"], color="#991b1b", linewidth=0.8, alpha=0.45, label="risk")
    axes[0].plot(timeline["window_end"], timeline["risk_roll_median"], color="#111827", linewidth=1.1, label="rolling median")
    axes[0].set_ylabel("baseline risk")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].set_title("Hollin Hill Phase Label Refinement Audit")

    axes[1].plot(timeline["window_end"], timeline["risk_roll_z"], label="risk rolling z", color="#7f1d1d")
    axes[1].plot(timeline["window_end"], timeline["p95_roll_z"], label="p95 strain-rate rolling z", color="#1d4ed8")
    axes[1].axhline(0, color="#111827", linewidth=0.7)
    axes[1].set_ylabel("robust z")
    axes[1].legend(loc="upper left", fontsize=8)

    axes[2].bar(timeline["window_end"], timeline["rainfall_mm_30min"], width=0.018, color="#2563eb", alpha=0.7, label="30 min")
    axes[2].plot(timeline["window_end"], timeline["rain_6h_mm"], color="#0f172a", linewidth=1.0, label="6 h")
    axes[2].set_ylabel("rainfall\nmm")
    axes[2].legend(loc="upper left", fontsize=8)

    axes[3].plot(timeline["window_end"], timeline["saa_eastern_since_rain"], label="east since rain", color="#15803d")
    axes[3].plot(timeline["window_end"], timeline["saa_western_max"], label="west relative", color="#65a30d", alpha=0.75)
    axes[3].set_ylabel("SAA rel.\ndisp.")
    axes[3].legend(loc="upper left", fontsize=8)
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

    offset_rows = candidates.dropna(subset=["candidate_time"]).copy()
    offset_rows = offset_rows.sort_values("offset_hours_candidate_minus_accepted")
    y = np.arange(len(offset_rows))
    colors = np.where(offset_rows["offset_hours_candidate_minus_accepted"] < 0, "#b45309", "#2563eb")
    axes[4].barh(y, offset_rows["offset_hours_candidate_minus_accepted"], color=colors, alpha=0.85)
    axes[4].axvline(0, color="#111827", linewidth=0.9)
    axes[4].set_yticks(y)
    axes[4].set_yticklabels(offset_rows["candidate_id"], fontsize=8)
    axes[4].set_xlabel("candidate offset from accepted event anchor (h)")
    axes[4].grid(True, axis="x", alpha=0.25)

    for ax in time_axes:
        ax.set_xlim(timeline["window_end"].min(), timeline["window_end"].max())
    fig.autofmt_xdate()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _fmt_time(value: object) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return str(value)


def _fmt_hours(value: object) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):+.2f}"


def _write_review_note(
    output: Path,
    candidates: pd.DataFrame,
    config: dict[str, Any],
    figure_output: Path,
    reference_repo_note: str,
) -> None:
    lines = [
        "# Hollin Hill Phase Label Refinement Audit",
        "",
        "This audit compares the currently accepted approximate phase anchors with data-driven "
        "candidate times from rainfall, DAS-risk, DAS-feature, and SAA evidence. It does not "
        "automatically replace `configs/hollin_hill_event_phases.yaml`.",
        "",
        "## Scope Decision",
        "",
        "The first manuscript is now locked as a Hollin Hill landslide-focused paper. "
        "Earthquake, flood, glacier, and broader multi-hazard claims remain future work.",
        "",
        "## Current Accepted Anchors",
        "",
    ]
    for event_name, event in config["critical_events"].items():
        lines.append(f"- `{event_name}`: `{event['time'].isoformat()}` - {event.get('description', '')}")
    lines.extend(
        [
            "",
            "## Candidate Boundary Evidence",
            "",
            "| candidate | target event | candidate time | accepted time | offset h | confidence |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for row in candidates.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row.candidate_id}`",
                    f"`{row.target_event}`",
                    f"`{_fmt_time(row.candidate_time)}`",
                    f"`{row.accepted_time}`",
                    _fmt_hours(row.offset_hours_candidate_minus_accepted),
                    str(row.confidence),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Negative offsets mean the data-driven candidate appears before the accepted event anchor.",
            "- Positive offsets mean the candidate appears after the accepted event anchor.",
            "- Early DAS-warning candidates should be interpreted as warning evidence, not automatic "
            "physical rupture-time relabeling.",
            "- SAA candidates are lower confidence because SAA sampling is coarser than DAS and the "
            "metric is a displacement milestone, not a direct strain-rate front label.",
            "",
            "## Recommended Label Action",
            "",
            "Keep the current accepted labels for the benchmark until the original `hhdas` notebook "
            "figures are reproduced side by side with this audit. For the manuscript, cite this "
            "audit as evidence that labels were stress-tested rather than silently assumed.",
            "",
            f"Figure: `{figure_output.as_posix()}`",
            "",
            "## Reference Notebook Status",
            "",
            reference_repo_note,
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


@app.command()
def main(
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    features: Path = typer.Option(Path("data/processed/hollin_hill/window_features_60s.csv"), "--features"),
    risk_timeline: Path = typer.Option(
        Path("reports/metrics/hollin_hill_baseline_risk_timeline.csv"),
        "--risk-timeline",
    ),
    candidates_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_phase_label_refinement_candidates.csv"),
        "--candidates-output",
    ),
    timeline_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_phase_label_refinement_timeline.csv"),
        "--timeline-output",
    ),
    table_output: Path = typer.Option(
        Path("reports/tables/table_8_label_refinement_candidates.csv"),
        "--table-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_phase_label_refinement_audit.png"),
        "--figure-output",
    ),
    review_note: Path = typer.Option(
        Path("docs/hollin_hill_phase_label_refinement_audit.md"),
        "--review-note",
    ),
    rolling_minutes: float = typer.Option(30.0, "--rolling-minutes", min=1.0),
    sustained_windows: int = typer.Option(5, "--sustained-windows", min=1),
) -> None:
    config = _load_config(phase_config)
    timeline = _build_timeline(features, risk_timeline, config, rolling_minutes=rolling_minutes)
    candidates = _build_candidates(timeline, config, sustained_windows=sustained_windows)
    candidates = candidates.sort_values(["target_event", "candidate_time"], na_position="last")

    candidates_output.parent.mkdir(parents=True, exist_ok=True)
    timeline_output.parent.mkdir(parents=True, exist_ok=True)
    table_output.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(candidates_output, index=False)
    timeline.to_csv(timeline_output, index=False)
    table_cols = [
        "candidate_id",
        "target_event",
        "candidate_time",
        "accepted_time",
        "offset_hours_candidate_minus_accepted",
        "confidence",
    ]
    candidates[table_cols].to_csv(table_output, index=False)
    _plot_audit(timeline, candidates, config, figure_output)
    _write_review_note(
        review_note,
        candidates,
        config,
        figure_output,
        reference_repo_note=(
            "The public reference repository currently lists `01_LF-DAS_processing.ipynb` "
            "and `02_LF-DAS_analysis.ipynb`. The next manual/external step is to reproduce "
            "the sequence figures from those notebooks and compare their annotated intervals "
            "against the candidates in this audit."
        ),
    )

    print(f"Wrote label-refinement candidates: {candidates_output}")
    print(f"Wrote label-refinement timeline: {timeline_output}")
    print(f"Wrote label-refinement table: {table_output}")
    print(f"Wrote label-refinement figure: {figure_output}")
    print(f"Wrote label-refinement note: {review_note}")
    print(candidates[table_cols].to_string(index=False))


if __name__ == "__main__":
    app()
