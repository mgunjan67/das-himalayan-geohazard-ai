from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml

app = typer.Typer()


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for event in config["critical_events"].values():
        event["time"] = pd.Timestamp(event["time"])
    return config


def _timestamp_or_none(value: object) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "na"}:
        return None
    return pd.Timestamp(text)


def _float_or_nan(value: object) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _load_method_rows(
    baseline_comparison: Path,
    ml_warning_comparison: Path,
    operating_points: Path,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    if baseline_comparison.exists():
        baseline = pd.read_csv(baseline_comparison)
        for row in baseline.to_dict(orient="records"):
            rows.append(
                {
                    "analysis_group": "baseline_comparison",
                    "method": row["baseline"],
                    "first_watch_or_warning": row.get("first_watch_or_warning"),
                    "first_warning": row.get("first_warning"),
                    "accepted_watch_lead_hours": row.get(
                        "lead_hours_first_watch_to_head_scarp_onset"
                    ),
                    "accepted_warning_lead_hours": row.get(
                        "lead_hours_first_warning_to_rupture"
                    ),
                    "n_alerts": row.get("n_alerts"),
                    "false_alerts_before_rainfall": row.get("false_alerts_before_rainfall"),
                }
            )

    if ml_warning_comparison.exists():
        ml = pd.read_csv(ml_warning_comparison)
        for row in ml.to_dict(orient="records"):
            rows.append(
                {
                    "analysis_group": "ml_default_replay",
                    "method": f"ml_{row['feature_set']}_{row['model']}",
                    "first_watch_or_warning": row.get("first_watch_or_warning"),
                    "first_warning": row.get("first_warning"),
                    "accepted_watch_lead_hours": row.get(
                        "lead_hours_first_watch_to_head_scarp_onset"
                    ),
                    "accepted_warning_lead_hours": row.get(
                        "lead_hours_first_warning_to_rupture"
                    ),
                    "n_alerts": row.get("n_alerts"),
                    "false_alerts_before_rainfall": row.get("false_alerts_before_rainfall"),
                }
            )

    if operating_points.exists():
        operating = pd.read_csv(operating_points)
        for row in operating.to_dict(orient="records"):
            rows.append(
                {
                    "analysis_group": "selected_operating_point",
                    "method": row["method"],
                    "first_watch_or_warning": row.get("first_watch_or_warning"),
                    "first_warning": row.get("first_warning"),
                    "accepted_watch_lead_hours": row.get(
                        "lead_hours_first_watch_to_head_scarp_onset"
                    ),
                    "accepted_warning_lead_hours": row.get(
                        "lead_hours_first_warning_to_rupture"
                    ),
                    "n_alerts": row.get("n_alerts"),
                    "false_alerts_before_rainfall": row.get("false_alerts_before_rainfall"),
                }
            )

    methods = pd.DataFrame(rows)
    if methods.empty:
        raise ValueError("No warning summaries were found to bootstrap.")
    return methods


def _lead_array(event_times: pd.DatetimeIndex, alert_time: pd.Timestamp | None) -> np.ndarray:
    if alert_time is None:
        return np.full(len(event_times), np.nan, dtype=float)
    leads = pd.Series(event_times - alert_time).dt.total_seconds().to_numpy(dtype=float) / 3600.0
    leads[event_times < alert_time] = np.nan
    return leads


def _label_jitter_samples(
    methods: pd.DataFrame,
    config: dict[str, Any],
    n_samples: int,
    label_jitter_minutes: float,
    random_seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    events = config["critical_events"]
    base_head = events["approximate_head_scarp_onset"]["time"]
    base_rupture = events["rupture_zone_triggering"]["time"]
    sample_id = np.arange(n_samples)
    head_offsets = rng.uniform(-label_jitter_minutes, label_jitter_minutes, size=n_samples)
    rupture_offsets = rng.uniform(-label_jitter_minutes, label_jitter_minutes, size=n_samples)
    head_times = base_head + pd.to_timedelta(head_offsets, unit="m")
    rupture_times = base_rupture + pd.to_timedelta(rupture_offsets, unit="m")

    frames = []
    for method in methods.itertuples(index=False):
        first_watch = _timestamp_or_none(method.first_watch_or_warning)
        first_warning = _timestamp_or_none(method.first_warning)
        first_watch_values = pd.Series(first_watch, index=sample_id, dtype="datetime64[ns]")
        first_warning_values = pd.Series(first_warning, index=sample_id, dtype="datetime64[ns]")
        watch_leads = _lead_array(head_times, first_watch)
        warning_leads = _lead_array(rupture_times, first_warning)
        frames.append(
            pd.DataFrame(
                {
                    "sample_id": sample_id,
                    "analysis_group": method.analysis_group,
                    "method": method.method,
                    "jittered_head_scarp_onset": head_times,
                    "jittered_rupture_triggering": rupture_times,
                    "first_watch_or_warning": first_watch_values,
                    "first_warning": first_warning_values,
                    "lead_hours_first_watch_to_head_scarp_onset": watch_leads,
                    "lead_hours_first_warning_to_rupture": warning_leads,
                    "accepted_watch_lead_hours": _float_or_nan(method.accepted_watch_lead_hours),
                    "accepted_warning_lead_hours": _float_or_nan(
                        method.accepted_warning_lead_hours
                    ),
                    "n_alerts": _float_or_nan(method.n_alerts),
                    "false_alerts_before_rainfall": _float_or_nan(
                        method.false_alerts_before_rainfall
                    ),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _quantile_summary(values: pd.Series) -> dict[str, float]:
    values = values.dropna().astype(float)
    if values.empty:
        return {"n": 0, "q025": np.nan, "q500": np.nan, "q975": np.nan}
    q025, q500, q975 = np.quantile(values, [0.025, 0.5, 0.975])
    return {"n": int(len(values)), "q025": float(q025), "q500": float(q500), "q975": float(q975)}


def _summarize_label_jitter(samples: pd.DataFrame, label_jitter_minutes: float) -> pd.DataFrame:
    rows = []
    metric_specs = [
        (
            "lead_hours_first_watch_to_head_scarp_onset",
            "accepted_watch_lead_hours",
            "WATCH lead to approximate head-scarp onset",
        ),
        (
            "lead_hours_first_warning_to_rupture",
            "accepted_warning_lead_hours",
            "WARNING lead to approximate rupture triggering",
        ),
    ]
    for (analysis_group, method), group in samples.groupby(["analysis_group", "method"]):
        for metric, accepted_col, description in metric_specs:
            summary = _quantile_summary(group[metric])
            accepted_values = group[accepted_col].dropna().astype(float)
            accepted = float(accepted_values.iloc[0]) if not accepted_values.empty else np.nan
            rows.append(
                {
                    "analysis": "label_timing_jitter",
                    "analysis_group": analysis_group,
                    "method": method,
                    "metric": metric,
                    "metric_description": description,
                    "unit": "hours",
                    "n": summary["n"],
                    "estimate": accepted,
                    "q025": summary["q025"],
                    "q500": summary["q500"],
                    "q975": summary["q975"],
                    "note": (
                        "Monte Carlo event-anchor jitter; approximate event times sampled "
                        f"uniformly within +/- {label_jitter_minutes:g} minutes."
                    ),
                }
            )
    return pd.DataFrame(rows)


def _threshold_robustness(sensitivity: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    robustness_rows = []
    summary_rows = []
    metric_specs = [
        (
            "lead_hours_first_warning_to_rupture",
            "WARNING lead to approximate rupture triggering across threshold grid",
            "hours",
        ),
        (
            "time_under_warning_hours",
            "Time under WARNING across threshold grid",
            "hours",
        ),
        ("n_alerts", "Number of alerts across threshold grid", "count"),
    ]
    for method, group in sensitivity.groupby("method"):
        eligible = group[
            (group["false_alerts_before_rainfall"] == 0)
            & (group["lead_hours_first_warning_to_rupture"].fillna(-np.inf) > 0)
        ].copy()
        total = int(len(group))
        n_eligible = int(len(eligible))
        robust_fraction = n_eligible / total if total else np.nan
        wide: dict[str, object] = {
            "method": method,
            "total_grid_points": total,
            "zero_false_warning_lead_grid_points": n_eligible,
            "robust_fraction": robust_fraction,
        }
        for metric, description, unit in metric_specs:
            summary = _quantile_summary(eligible[metric]) if not eligible.empty else _quantile_summary(pd.Series(dtype=float))
            prefix = metric.replace("lead_hours_first_warning_to_rupture", "warning_lead")
            prefix = prefix.replace("time_under_warning_hours", "warning_time")
            wide[f"{prefix}_q025"] = summary["q025"]
            wide[f"{prefix}_q500"] = summary["q500"]
            wide[f"{prefix}_q975"] = summary["q975"]
            summary_rows.append(
                {
                    "analysis": "threshold_grid_sensitivity",
                    "analysis_group": "zero_false_positive_threshold_grid",
                    "method": method,
                    "metric": metric,
                    "metric_description": description,
                    "unit": unit,
                    "n": summary["n"],
                    "estimate": summary["q500"],
                    "q025": summary["q025"],
                    "q500": summary["q500"],
                    "q975": summary["q975"],
                    "note": (
                        "Distribution across threshold-grid operating points with zero "
                        "pre-rainfall false alerts and positive WARNING lead."
                    ),
                }
            )
        robustness_rows.append(wide)
    return pd.DataFrame(robustness_rows), pd.DataFrame(summary_rows)


def _pretty_method(method: str) -> str:
    replacements = {
        "baseline_das_rain": "baseline DAS + rain",
        "das_rain_gated": "DAS + rain gated",
        "das_only": "DAS only",
        "rainfall_only": "rainfall only",
        "das_rain_strict": "DAS + rain strict",
        "ml_das_rain_logistic_regression": "ML DAS + rain LR",
        "ml_das_rain_hist_gradient_boosting": "ML DAS + rain HGB",
        "ml_das_rain_random_forest": "ML DAS + rain RF",
        "ml_das_only_logistic_regression": "ML DAS-only LR",
        "ml_das_only_hist_gradient_boosting": "ML DAS-only HGB",
        "ml_das_only_random_forest": "ML DAS-only RF",
    }
    return replacements.get(method, method.replace("_", " "))


def _plot_intervals(summary: pd.DataFrame, output: Path) -> None:
    label_rows = summary[
        (summary["analysis"] == "label_timing_jitter")
        & (summary["metric"] == "lead_hours_first_warning_to_rupture")
        & (summary["analysis_group"].isin(["selected_operating_point", "baseline_comparison"]))
    ].copy()
    threshold_rows = summary[
        (summary["analysis"] == "threshold_grid_sensitivity")
        & (summary["metric"] == "lead_hours_first_warning_to_rupture")
    ].copy()

    label_rows = label_rows.dropna(subset=["q500"]).sort_values("q500", ascending=False).head(10)
    threshold_rows = threshold_rows.dropna(subset=["q500"]).sort_values("q500", ascending=False).head(10)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=False)
    for ax, rows, title in [
        (axes[0], label_rows, "Label-timing sensitivity"),
        (axes[1], threshold_rows, "Threshold-grid sensitivity"),
    ]:
        if rows.empty:
            ax.text(0.5, 0.5, "No eligible intervals", ha="center", va="center")
            ax.set_axis_off()
            continue
        y = np.arange(len(rows))
        x = rows["q500"].to_numpy(dtype=float)
        lower = np.maximum(0, x - rows["q025"].to_numpy(dtype=float))
        upper = np.maximum(0, rows["q975"].to_numpy(dtype=float) - x)
        ax.errorbar(x, y, xerr=[lower, upper], fmt="o", color="#1f2937", ecolor="#64748b")
        ax.axvline(0, color="#991b1b", linestyle="--", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([_pretty_method(method) for method in rows["method"]])
        ax.invert_yaxis()
        ax.set_xlabel("WARNING lead to rupture trigger (h)")
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.25)
    fig.suptitle("Hollin Hill Warning Robustness Intervals", y=0.98)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _fmt(value: object, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def _note_line(summary: pd.DataFrame, method: str, group: str) -> str:
    row = summary[
        (summary["analysis"] == "label_timing_jitter")
        & (summary["analysis_group"] == group)
        & (summary["method"] == method)
        & (summary["metric"] == "lead_hours_first_warning_to_rupture")
    ]
    if row.empty:
        return f"- `{method}`: no eligible WARNING lead interval."
    record = row.iloc[0]
    return (
        f"- `{method}`: accepted lead={_fmt(record['estimate'])} h; "
        f"label-jitter 95% interval=[{_fmt(record['q025'])}, {_fmt(record['q975'])}] h."
    )


def _write_note(
    output: Path,
    summary: pd.DataFrame,
    robustness: pd.DataFrame,
    label_jitter_minutes: float,
) -> None:
    baseline = robustness[robustness["method"] == "baseline_das_rain"]
    robust_line = "- `baseline_das_rain`: no eligible threshold-grid summary."
    if not baseline.empty:
        row = baseline.iloc[0]
        robust_line = (
            "- `baseline_das_rain`: "
            f"{int(row['zero_false_warning_lead_grid_points'])}/"
            f"{int(row['total_grid_points'])} threshold-grid points had zero pre-rainfall "
            "false alerts and positive WARNING lead; "
            f"median lead={_fmt(row['warning_lead_q500'])} h."
        )

    lines = [
        "# Hollin Hill Warning Uncertainty Note",
        "",
        "This note is generated by `scripts/bootstrap_hollin_hill_warning_metrics.py`.",
        "",
        "## What This Quantifies",
        "",
        "The current benchmark has one public landslide event and approximate literature-derived "
        "phase times. Because of that, these intervals are sensitivity intervals, not independent "
        "multi-event confidence intervals.",
        "",
        f"1. Label-timing sensitivity samples the head-scarp and rupture event anchors uniformly "
        f"within +/- {label_jitter_minutes:g} minutes and recomputes lead times from fixed alerts.",
        "2. Threshold-grid sensitivity summarizes operating points with zero pre-rainfall false "
        "alerts and positive WARNING lead.",
        "",
        "## Headline Label-Timing Results",
        "",
        _note_line(summary, "das_rain_gated", "baseline_comparison"),
        _note_line(summary, "baseline_das_rain", "selected_operating_point"),
        _note_line(summary, "ml_das_only_hist_gradient_boosting", "selected_operating_point"),
        _note_line(summary, "ml_das_rain_logistic_regression", "selected_operating_point"),
        "",
        "## Headline Threshold Robustness",
        "",
        robust_line,
        "",
        "## Manuscript Wording Guardrail",
        "",
        "Use wording such as `robustness/sensitivity interval under approximate label timing` and "
        "`threshold-grid sensitivity`. Do not call these independent event-level confidence "
        "intervals until at least one additional event or site is evaluated.",
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


@app.command()
def main(
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    baseline_comparison: Path = typer.Option(
        Path("reports/metrics/hollin_hill_baseline_comparison.csv"),
        "--baseline-comparison",
    ),
    ml_warning_comparison: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ml_warning_comparison.csv"),
        "--ml-warning-comparison",
    ),
    operating_points: Path = typer.Option(
        Path("reports/metrics/hollin_hill_operating_points.csv"),
        "--operating-points",
    ),
    threshold_sensitivity: Path = typer.Option(
        Path("reports/metrics/hollin_hill_threshold_sensitivity.csv"),
        "--threshold-sensitivity",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_uncertainty_summary.csv"),
        "--summary-output",
    ),
    samples_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_label_jitter_samples.csv"),
        "--samples-output",
    ),
    robustness_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_threshold_robustness.csv"),
        "--robustness-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_uncertainty_intervals.png"),
        "--figure-output",
    ),
    note_output: Path = typer.Option(
        Path("docs/hollin_hill_uncertainty_note.md"),
        "--note-output",
    ),
    n_samples: int = typer.Option(5000, "--n-samples", min=100),
    label_jitter_minutes: float = typer.Option(60.0, "--label-jitter-minutes", min=0.0),
    random_seed: int = typer.Option(20260703, "--random-seed"),
    write_samples: bool = typer.Option(True, "--write-samples/--no-write-samples"),
) -> None:
    config = _load_config(phase_config)
    methods = _load_method_rows(baseline_comparison, ml_warning_comparison, operating_points)
    samples = _label_jitter_samples(
        methods=methods,
        config=config,
        n_samples=n_samples,
        label_jitter_minutes=label_jitter_minutes,
        random_seed=random_seed,
    )
    label_summary = _summarize_label_jitter(samples, label_jitter_minutes)

    if not threshold_sensitivity.exists():
        raise FileNotFoundError(f"Threshold sensitivity file not found: {threshold_sensitivity}")
    sensitivity = pd.read_csv(threshold_sensitivity)
    robustness, threshold_summary = _threshold_robustness(sensitivity)
    summary = pd.concat([label_summary, threshold_summary], ignore_index=True)

    for path in [summary_output, robustness_output, figure_output, note_output]:
        path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_output, index=False)
    robustness.to_csv(robustness_output, index=False)
    if write_samples:
        samples_output.parent.mkdir(parents=True, exist_ok=True)
        samples.to_csv(samples_output, index=False)
    _plot_intervals(summary, figure_output)
    _write_note(note_output, summary, robustness, label_jitter_minutes)

    print(f"Wrote uncertainty summary: {summary_output}")
    print(f"Wrote threshold robustness: {robustness_output}")
    if write_samples:
        print(f"Wrote label-jitter samples: {samples_output}")
    print(f"Wrote uncertainty figure: {figure_output}")
    print(f"Wrote uncertainty note: {note_output}")
    print(
        summary[
            [
                "analysis",
                "analysis_group",
                "method",
                "metric",
                "n",
                "estimate",
                "q025",
                "q500",
                "q975",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    app()
