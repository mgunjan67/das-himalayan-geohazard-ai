from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import typer
import yaml

app = typer.Typer()


GROUP_COLORS = {
    "Transparent": "#374151",
    "ML": "#2563eb",
    "DL": "#7c3aed",
    "Sequence": "#059669",
    "Ensemble": "#dc2626",
    "Transfer": "#0f766e",
    "Control": "#f59e0b",
}

PHASE_COLORS = {
    "background": "#f8fafc",
    "rainfall_loading": "#dbeafe",
    "head_scarp_initiation": "#fde68a",
    "rupture_triggering": "#fed7aa",
    "retrogression_and_peak_deformation": "#fecaca",
    "post_peak_stabilization": "#dcfce7",
}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _read_phase_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _save_figure(fig: plt.Figure, output: Path, dpi: int = 240) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    fig.savefig(output.with_suffix(".pdf"))


def _short_model(value: str) -> str:
    replacements = {
        "logistic_regression": "LogReg",
        "hist_gradient_boosting": "HGB",
        "random_forest": "RF",
        "hybrid_cnn_rain": "Hybrid CNN",
        "hybrid_residual_cnn_rain": "Hybrid ResCNN",
        "compact_cnn": "Compact CNN",
        "residual_cnn": "ResCNN",
        "sequence_cnn_gru_rain": "CNN-GRU rain",
        "sequence_cnn_gru": "CNN-GRU",
        "rain_equal_average": "Rain avg",
        "rain_stacked_logistic": "Rain stack",
        "all_stacked_logistic": "All stack",
        "das_only_equal_average": "DAS avg",
        "frozen_residual_gru_brienz_autoencoder": "Brienz frozen GRU",
        "frozen_residual_gru_random": "Random frozen GRU",
        "frozen_residual_gru_hollin_supervised": "Hollin frozen GRU",
        "frozen_residual_gru_rain_brienz_autoencoder": "Brienz frozen GRU rain",
        "frozen_residual_gru_rain_random": "Random frozen GRU rain",
        "frozen_residual_gru_rain_hollin_supervised": "Hollin frozen GRU rain",
        "residual_sequence_cnn_gru_brienz_autoencoder": "Brienz ResCNN-GRU",
        "residual_sequence_cnn_gru_scratch": "Scratch ResCNN-GRU",
        "residual_sequence_cnn_gru_rain_brienz_autoencoder": "Brienz ResCNN-GRU rain",
        "residual_sequence_cnn_gru_rain_scratch": "Scratch ResCNN-GRU rain",
    }
    return replacements.get(value, value)


def _classification_rows(tables_dir: Path) -> pd.DataFrame:
    rows = []
    specs = [
        ("ML", tables_dir / "table_4_ml_classification_metrics.csv"),
        ("DL", tables_dir / "table_9_dl_classification_metrics.csv"),
        ("Sequence", tables_dir / "table_12_sequence_classification_metrics.csv"),
        ("Ensemble", tables_dir / "table_15_ensemble_classification_metrics.csv"),
        ("Transfer", tables_dir / "table_18_sequence_frozen_transfer_metrics.csv"),
        ("Transfer", tables_dir / "table_23_sequence_end_to_end_transfer_metrics.csv"),
    ]
    for group, path in specs:
        df = _read(path)
        if df.empty:
            continue
        for row in df.itertuples(index=False):
            rows.append(
                {
                    "group": group,
                    "label": f"{group}: {_short_model(str(row.model))}",
                    "balanced_accuracy": float(row.balanced_accuracy),
                    "average_precision": float(row.average_precision),
                    "f1": float(row.f1),
                }
            )
    return pd.DataFrame(rows)


def _warning_rows(tables_dir: Path) -> pd.DataFrame:
    rows = []
    baseline = _read(tables_dir / "table_3_baseline_warning_comparison.csv")
    if not baseline.empty:
        for row in baseline.itertuples(index=False):
            rows.append(
                {
                    "group": "Transparent",
                    "label": f"Base: {str(row.baseline).replace('_', ' ')}",
                    "lead": row.lead_hours_first_warning_to_rupture,
                    "warning_time": row.time_under_warning_hours,
                    "false_alerts": row.false_alerts_before_rainfall,
                }
            )
    specs = [
        ("ML", tables_dir / "table_5_ml_warning_replay.csv"),
        ("DL", tables_dir / "table_10_dl_warning_replay.csv"),
        ("Sequence", tables_dir / "table_13_sequence_warning_replay.csv"),
        ("Ensemble", tables_dir / "table_16_ensemble_warning_replay.csv"),
        ("Transfer", tables_dir / "table_19_sequence_frozen_transfer_warning_replay.csv"),
        ("Transfer", tables_dir / "table_24_sequence_end_to_end_transfer_warning_replay.csv"),
    ]
    for group, path in specs:
        df = _read(path)
        if df.empty:
            continue
        for row in df.itertuples(index=False):
            rows.append(
                {
                    "group": group,
                    "label": f"{group}: {_short_model(str(row.model))}",
                    "lead": row.lead_hours_first_warning_to_rupture,
                    "warning_time": row.time_under_warning_hours,
                    "false_alerts": row.false_alerts_before_rainfall,
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["lead"] = pd.to_numeric(out["lead"], errors="coerce")
    out["warning_time"] = pd.to_numeric(out["warning_time"], errors="coerce")
    out["false_alerts"] = pd.to_numeric(out["false_alerts"], errors="coerce").fillna(0)
    return out


def _plot_classification(df: pd.DataFrame, output: Path) -> None:
    if df.empty:
        return
    df = df.sort_values("average_precision", ascending=True).tail(18)
    fig, ax = plt.subplots(figsize=(10.5, max(5.5, 0.34 * len(df))))
    y = np.arange(len(df))
    colors = [GROUP_COLORS.get(group, "#111827") for group in df["group"]]
    ax.barh(y - 0.18, df["average_precision"], height=0.34, color=colors, alpha=0.90, label="Average precision")
    ax.barh(y + 0.18, df["balanced_accuracy"], height=0.34, color=colors, alpha=0.45, label="Balanced accuracy")
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=8)
    ax.set_xlim(0, 1.04)
    ax.set_xlabel("score")
    ax.set_title("Hollin Hill Held-Out Section Classification Summary")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save_figure(fig, output, dpi=220)
    plt.close(fig)


def _plot_warning(df: pd.DataFrame, output: Path) -> None:
    df = df.dropna(subset=["lead", "warning_time"]).copy()
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(11.8, 7.4))
    for group, group_df in df.groupby("group"):
        if group == "Transparent":
            ax.scatter(
                group_df["warning_time"],
                group_df["lead"],
                s=86 + 25 * group_df["false_alerts"],
                facecolors="none",
                edgecolor=GROUP_COLORS.get(group, "#111827"),
                marker="s",
                linewidth=1.3,
                alpha=0.95,
                label="Transparent rule baseline",
            )
            continue
        ax.scatter(
            group_df["warning_time"],
            group_df["lead"],
            s=70 + 25 * group_df["false_alerts"],
            color=GROUP_COLORS.get(group, "#111827"),
            edgecolor="black",
            linewidth=0.5,
            alpha=0.85,
            label=group,
        )
    unsafe = df[df["false_alerts"] > 0]
    if not unsafe.empty:
        ax.scatter(
            unsafe["warning_time"],
            unsafe["lead"],
            marker="x",
            s=92,
            color="#991b1b",
            linewidth=1.7,
            label="pre-rain false alerts",
            zorder=4,
        )
    top = df.sort_values(["lead", "warning_time"], ascending=[False, True]).head(5)
    offsets = [(-8, 12), (10, 14), (12, -18), (-70, 18), (12, 26)]
    for idx, row in enumerate(top.itertuples(index=False)):
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            row.label,
            (row.warning_time, row.lead),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            arrowprops=dict(arrowstyle="-", color="#475569", linewidth=0.4, shrinkA=0, shrinkB=3),
        )
    ax.axhline(0, color="#991b1b", linestyle="--", linewidth=0.8)
    ax.set_xlabel("high-alert duration (h)")
    ax.set_ylabel("lead to rupture trigger (h)")
    ax.set_title("Lead-Time Tradeoff Across Real-Data Models")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=9, frameon=True, loc="upper right")
    ax.text(
        0.02,
        0.03,
        "Open squares: all-section transparent rule replay;\nfilled circles: held-out section-6 model replay.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )
    fig.tight_layout()
    _save_figure(fig, output, dpi=240)
    plt.close(fig)


def _plot_transfer_summary(tables_dir: Path, output: Path) -> None:
    frozen = _read(tables_dir / "table_21_sequence_frozen_transfer_seed_summary.csv")
    e2e = _read(tables_dir / "table_26_sequence_end_to_end_transfer_seed_summary.csv")
    frozen_delta = _read(tables_dir / "table_22_sequence_frozen_transfer_seed_deltas.csv")
    e2e_delta = _read(tables_dir / "table_27_sequence_end_to_end_transfer_seed_deltas.csv")
    seed42_metrics = _read(tables_dir / "table_23_sequence_end_to_end_transfer_metrics.csv")
    if frozen.empty and e2e.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.8), gridspec_kw={"width_ratios": [1.0, 1.3]})

    bar_labels: list[str] = []
    bar_means: list[float] = []
    bar_errs: list[float] = []
    bar_colors: list[str] = []

    def add_bar(df: pd.DataFrame, init: str, label: str, color: str) -> None:
        if df.empty:
            return
        rows = df[df["initialization"] == init]
        if rows.empty:
            return
        row = rows.iloc[0]
        bar_labels.append(label)
        bar_means.append(float(row["average_precision_mean"]))
        bar_errs.append(float(row["average_precision_std"]))
        bar_colors.append(color)

    add_bar(frozen, "random", "Frozen DAS-only\nrandom", "#94a3b8")
    add_bar(frozen, "brienz_autoencoder", "Frozen DAS-only\nBrienz", GROUP_COLORS["Transfer"])
    add_bar(e2e, "scratch", "E2E rain\nscratch", "#94a3b8")
    add_bar(e2e, "brienz_autoencoder", "E2E rain\nBrienz", GROUP_COLORS["Transfer"])

    ax = axes[0]
    x = np.arange(len(bar_labels))
    ax.bar(x, bar_means, yerr=bar_errs, capsize=4, color=bar_colors, edgecolor="#0f172a", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("test average precision")
    ax.set_title("Three-Seed Transfer Performance", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    for idx, value in enumerate(bar_means):
        ax.text(idx, value + 0.035, f"{value:.3f}", ha="center", va="bottom", fontsize=9)

    ax = axes[1]
    width = 0.34
    seeds = sorted(set(frozen_delta.get("seed", pd.Series(dtype=int))).union(set(e2e_delta.get("seed", pd.Series(dtype=int)))))
    positions = np.arange(len(seeds))
    if not frozen_delta.empty:
        vals = [
            float(frozen_delta.loc[frozen_delta["seed"] == seed, "delta_average_precision"].iloc[0])
            if seed in set(frozen_delta["seed"])
            else np.nan
            for seed in seeds
        ]
        ax.bar(positions - width / 2, vals, width, color="#14b8a6", label="Frozen DAS-only Brienz - random")
    if not e2e_delta.empty:
        vals = [
            float(e2e_delta.loc[e2e_delta["seed"] == seed, "delta_average_precision"].iloc[0])
            if seed in set(e2e_delta["seed"])
            else np.nan
            for seed in seeds
        ]
        ax.bar(positions + width / 2, vals, width, color="#0f766e", label="E2E rain Brienz - scratch")

    if not seed42_metrics.empty:
        das_rows = seed42_metrics[seed42_metrics["feature_set"] == "das_sequence_residual"]
        if {"brienz_autoencoder", "scratch"}.issubset(set(das_rows["initialization"])):
            brienz_ap = float(das_rows.loc[das_rows["initialization"] == "brienz_autoencoder", "average_precision"].iloc[0])
            scratch_ap = float(das_rows.loc[das_rows["initialization"] == "scratch", "average_precision"].iloc[0])
            ax.scatter(
                [len(seeds) + 0.65],
                [brienz_ap - scratch_ap],
                marker="x",
                s=95,
                linewidth=2.0,
                color="#b91c1c",
                label="Seed-42 DAS-only E2E boundary",
                zorder=5,
            )
            ax.text(
                len(seeds) + 0.86,
                brienz_ap - scratch_ap,
                f"{brienz_ap - scratch_ap:.3f}",
                ha="left",
                va="center",
                fontsize=9,
                color="#7f1d1d",
            )

    ax.axhline(0, color="#0f172a", linewidth=0.8)
    ax.set_xticks(list(positions) + ([len(seeds) + 0.65] if not seed42_metrics.empty else []))
    ax.set_xticklabels([str(seed) for seed in seeds] + (["seed42\nDAS-only"] if not seed42_metrics.empty else []), fontsize=9)
    ax.set_ylabel("average-precision gain")
    ax.set_title("Per-Seed Gains And Boundary Condition", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", frameon=True)
    ax.set_xlim(-0.6, len(seeds) + 1.15)

    fig.suptitle("Brienz-to-Hollin Representation Transfer", fontsize=14)
    fig.tight_layout()
    _save_figure(fig, output, dpi=240)
    plt.close(fig)


def _plot_leakage_controls(tables_dir: Path, output: Path) -> None:
    metrics = _read(tables_dir / "table_28_leakage_control_classification_metrics.csv")
    replay = _read(tables_dir / "table_29_leakage_control_warning_replay.csv")
    if metrics.empty or replay.empty:
        return

    name_map = {
        "rainfall_only": "Rainfall\nonly",
        "event_clock_only": "Event clock\nonly",
        "rainfall_plus_event_clock": "Rainfall +\nevent clock",
    }
    metrics = metrics.copy()
    replay = replay.copy()
    metrics["label"] = metrics["feature_set"].map(name_map).fillna(metrics["feature_set"])
    replay["label"] = replay["feature_set"].map(name_map).fillna(replay["feature_set"])
    for col in ["balanced_accuracy", "average_precision"]:
        metrics[col] = pd.to_numeric(metrics[col], errors="coerce")
    for col in ["lead_hours_first_warning_to_rupture", "time_under_warning_hours", "false_alerts_before_rainfall"]:
        replay[col] = pd.to_numeric(replay[col], errors="coerce")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.0, 1.05]})
    x = np.arange(len(metrics))
    width = 0.34
    colors = ["#2563eb", "#f59e0b", "#0f766e"]

    ax = axes[0]
    ax.bar(x - width / 2, metrics["average_precision"], width, color=colors, alpha=0.92, label="Average precision")
    ax.bar(x + width / 2, metrics["balanced_accuracy"], width, color=colors, alpha=0.45, label="Balanced accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["label"], fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("held-out section score", fontsize=10)
    ax.set_title("Chronology Controls Classify The Event", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9, loc="lower right", frameon=True)
    for idx, row in enumerate(metrics.itertuples(index=False)):
        ax.text(idx - width / 2, row.average_precision + 0.025, f"{row.average_precision:.3f}", ha="center", fontsize=9)
        ax.text(idx + width / 2, row.balanced_accuracy + 0.025, f"{row.balanced_accuracy:.3f}", ha="center", fontsize=9)

    ax = axes[1]
    jitter = {
        "rainfall_only": -0.18,
        "rainfall_plus_event_clock": 0.32,
        "event_clock_only": -0.35,
    }
    replay["plot_warning_hours"] = [
        row.time_under_warning_hours + jitter.get(row.feature_set, 0.0)
        for row in replay.itertuples(index=False)
    ]
    ax.scatter(
        replay["plot_warning_hours"],
        replay["lead_hours_first_warning_to_rupture"],
        s=145,
        color=colors,
        edgecolor="#111827",
        linewidth=0.8,
        zorder=3,
    )
    for row in replay.itertuples(index=False):
        if row.feature_set not in {"rainfall_only", "event_clock_only"}:
            continue
        if row.feature_set == "event_clock_only":
            xytext = (-95, -8)
        else:
            xytext = (-62, 20)
        ha = "left"
        ax.annotate(
            row.label.replace("\n", " "),
            (row.plot_warning_hours, row.lead_hours_first_warning_to_rupture),
            xytext=xytext,
            textcoords="offset points",
            fontsize=9,
            ha=ha,
            arrowprops=dict(arrowstyle="-", color="#475569", linewidth=0.5),
        )
    ax.axhline(9.35, color="#991b1b", linestyle="--", linewidth=0.9, label="9.35 h hybrid-model lead")
    ax.set_xlim(15.0, 33.4)
    ax.set_ylim(9.05, 13.85)
    ax.set_xlabel("high-alert duration (h)", fontsize=10)
    ax.set_ylabel("lead to rupture trigger (h)", fontsize=10)
    ax.set_title("Control Replay Bounds The Chronology Claim", fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc="upper left", frameon=True)

    fig.suptitle("Leakage And Event-Chronology Controls", fontsize=14)
    fig.tight_layout()
    _save_figure(fig, output, dpi=260)
    plt.close(fig)


def _plot_phase_evidence(metrics_dir: Path, phase_config: Path, output: Path) -> None:
    timeline = _read(metrics_dir / "hollin_hill_phase_timeline.csv")
    config = _read_phase_config(phase_config)
    if timeline.empty or not config:
        return

    timeline["window_end"] = pd.to_datetime(timeline["window_end"])
    for col in ["risk_score", "rain_6h_mm", "saa_eastern_max", "saa_western_max"]:
        timeline[col] = pd.to_numeric(timeline[col], errors="coerce")

    phases = config.get("phase_definitions", [])
    events = config.get("critical_events", {})
    phase_label_map = {
        "background": "background",
        "rainfall_loading": "rainfall loading",
        "head_scarp_initiation": "head-scarp\ninitiation",
        "rupture_triggering": "rupture-zone\ntriggering",
        "retrogression_and_peak_deformation": "retrogression /\npeak deformation",
        "post_peak_stabilization": "post-peak\nstabilization",
    }

    fig, axes = plt.subplots(4, 1, figsize=(12.8, 8.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.2, 1, 0.55]})

    def shade(ax) -> None:
        for phase in phases:
            name = str(phase["name"])
            start = pd.to_datetime(phase["start"])
            end = pd.to_datetime(phase["end"])
            ax.axvspan(start, end, color=PHASE_COLORS.get(name, "#f1f5f9"), alpha=0.28, linewidth=0)

    for ax in axes[:3]:
        shade(ax)
        ax.grid(True, alpha=0.22)

    axes[0].plot(timeline["window_end"], timeline["rain_6h_mm"], color="#2563eb", linewidth=1.5)
    axes[0].set_ylabel("6 h rain\n(mm)")
    axes[0].set_title("Hollin Hill Phase Evidence And Alert Targets")

    axes[1].plot(timeline["window_end"], timeline["risk_score"], color="#0f766e", linewidth=1.2)
    axes[1].set_ylabel("DAS anomaly\nscore")

    axes[2].plot(timeline["window_end"], timeline["saa_eastern_max"], color="#7c2d12", linewidth=1.3, label="eastern lobe")
    axes[2].plot(timeline["window_end"], timeline["saa_western_max"], color="#92400e", linewidth=1.1, linestyle="--", label="western lobe")
    axes[2].set_ylabel("SAA relative\nmovement")
    axes[2].legend(fontsize=8, loc="upper left")

    ax_phase = axes[3]
    ax_phase.set_ylim(0, 1)
    ax_phase.set_yticks([])
    ax_phase.set_ylabel("phase")
    for phase in phases:
        name = str(phase["name"])
        start = pd.to_datetime(phase["start"])
        end = pd.to_datetime(phase["end"])
        ax_phase.axvspan(start, end, color=PHASE_COLORS.get(name, "#f1f5f9"), alpha=0.95, linewidth=0)
        mid = start + (end - start) / 2
        ax_phase.text(mid, 0.5, phase_label_map.get(name, name.replace("_", " ")), ha="center", va="center", fontsize=7)

    event_labels = {
        "rainfall_start": "rainfall start",
        "approximate_head_scarp_onset": "head-scarp target",
        "rupture_zone_triggering": "high-alert target",
        "peak_rupture_zone_strain_rate": "peak strain-rate",
    }
    label_offsets = {
        "rainfall_start": 0.86,
        "approximate_head_scarp_onset": 0.76,
        "rupture_zone_triggering": 0.66,
        "peak_rupture_zone_strain_rate": 0.56,
    }
    for key, event in events.items():
        if key not in event_labels:
            continue
        time = pd.to_datetime(event["time"])
        for ax in axes:
            ax.axvline(time, color="#111827", linewidth=0.8, linestyle="--", alpha=0.68)
        axes[0].text(
            time,
            label_offsets.get(key, 0.82),
            event_labels[key],
            rotation=90,
            ha="right",
            va="center",
            fontsize=7,
            color="#111827",
            transform=axes[0].get_xaxis_transform(),
        )

    axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=8))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    axes[-1].set_xlabel("time (UTC)")
    axes[0].set_xlim(timeline["window_end"].min(), timeline["window_end"].max())
    fig.text(
        0.5,
        0.01,
        "Phase anchors are literature-derived approximate intervals used for retrospective alert benchmarking, not dense expert relabeling.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save_figure(fig, output, dpi=240)
    plt.close(fig)


def _plot_workflow(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.set_axis_off()
    labels = [
        ("Public Hollin Hill\nDAS + rain + SAA", 0.06, 0.56),
        ("Phase labels\nand review", 0.24, 0.56),
        ("Transparent\nalert baseline", 0.42, 0.74),
        ("ML / CNN /\nCNN-GRU / transfer", 0.42, 0.38),
        ("Alert replay\nand threshold grid", 0.62, 0.56),
        ("Robustness,\nexplainability", 0.80, 0.74),
        ("Paper tables,\nfigures, manuscript", 0.80, 0.38),
    ]
    box = dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#334155", linewidth=1.2)
    for text, x, y in labels:
        ax.text(x, y, text, ha="center", va="center", fontsize=10, bbox=box, transform=ax.transAxes)
    arrows = [
        ((0.14, 0.56), (0.20, 0.56)),
        ((0.32, 0.60), (0.37, 0.71)),
        ((0.32, 0.52), (0.37, 0.41)),
        ((0.50, 0.72), (0.57, 0.60)),
        ((0.50, 0.40), (0.57, 0.52)),
        ((0.70, 0.60), (0.76, 0.71)),
        ((0.70, 0.52), (0.76, 0.41)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="#0f172a", linewidth=1.3),
        )
    ax.text(
        0.50,
        0.08,
        "Retrospective single-event benchmark: all claims require lead time, false alerts, high-alert duration, and validation caveats.",
        ha="center",
        va="center",
        fontsize=9,
        color="#334155",
        transform=ax.transAxes,
    )
    fig.tight_layout()
    _save_figure(fig, output, dpi=220)
    plt.close(fig)


@app.command()
def main(
    tables_dir: Path = typer.Option(Path("reports/tables"), "--tables-dir"),
    metrics_dir: Path = typer.Option(Path("reports/metrics"), "--metrics-dir"),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml"), "--phase-config"),
    output_dir: Path = typer.Option(Path("reports/figures/publication"), "--output-dir"),
    figure_index_output: Path = typer.Option(
        Path("reports/figures/publication/figure_index.md"),
        "--figure-index-output",
    ),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    classification = _classification_rows(tables_dir)
    warning = _warning_rows(tables_dir)
    phase_path = output_dir / "figure_1_hollin_phase_evidence.png"
    workflow_path = output_dir / "figure_2_reproducible_workflow.png"
    class_path = output_dir / "figure_3_model_classification_summary.png"
    warning_path = output_dir / "figure_4_warning_tradeoff_summary.png"
    transfer_path = output_dir / "figure_5_brienz_transfer_summary.png"
    leakage_path = output_dir / "figure_6_leakage_control_summary.png"
    _plot_classification(classification, class_path)
    _plot_warning(warning, warning_path)
    _plot_workflow(workflow_path)
    _plot_transfer_summary(tables_dir, transfer_path)
    _plot_leakage_controls(tables_dir, leakage_path)
    _plot_phase_evidence(metrics_dir, phase_config, phase_path)
    figure_index_output.write_text(
        "\n".join(
            [
                "# Publication Figure Index",
                "",
                "- `figure_1_hollin_phase_evidence.png`: Hollin Hill phase evidence and alert-target anchors.",
                "- Main figures are also exported as vector `.pdf` files for LaTeX inclusion.",
                "- `figure_6_leakage_control_summary.png`: main-text leakage and event-clock controls bounding the chronology claim.",
                "- `figure_4_warning_tradeoff_summary.png`: main-text lead versus high-alert-duration tradeoff.",
                "- `figure_5_brienz_transfer_summary.png`: main-text Brienz-to-Hollin transfer gains and boundary condition.",
                "- `figure_2_reproducible_workflow.png`: supplementary benchmark workflow and claim boundary.",
                "- `figure_3_model_classification_summary.png`: supplementary held-out-section model-zoo classification summary.",
                "",
                "Captions and supplementary-figure recommendations are in",
                "`docs/publication_figure_captions.md`.",
                "",
                "Detailed supporting figures remain under `reports/figures/`.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Wrote publication figures to: {output_dir}")
    print(f"Wrote figure index: {figure_index_output}")


if __name__ == "__main__":
    app()
