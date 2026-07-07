from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

app = typer.Typer()


def _fmt(value, digits: int = 2) -> str:
    if pd.isna(value):
        return "NA"
    if isinstance(value, str):
        return value
    return f"{float(value):.{digits}f}"


def _markdown_table(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


@app.command()
def main(
    output_dir: Path = typer.Option(Path("reports/tables"), "--output-dir"),
    brief_output: Path = typer.Option(Path("reports/hollin_hill_results_brief.md"), "--brief-output"),
    metadata_path: Path = typer.Option(Path("data/processed/hollin_hill/hollin_hill_metadata.json"), "--metadata"),
    phase_summary_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_phase_evidence_summary.csv"),
        "--phase-summary",
    ),
    baseline_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_baseline_comparison.csv"),
        "--baseline-comparison",
    ),
    ml_metrics_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ml_metrics.csv"),
        "--ml-metrics",
    ),
    ml_warning_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ml_warning_comparison.csv"),
        "--ml-warning",
    ),
    dl_metrics_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_metrics.csv"),
        "--dl-metrics",
    ),
    dl_warning_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_warning_comparison.csv"),
        "--dl-warning",
    ),
    dl_operating_points_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_operating_points.csv"),
        "--dl-operating-points",
    ),
    sequence_metrics_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_metrics.csv"),
        "--sequence-metrics",
    ),
    sequence_warning_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_warning_comparison.csv"),
        "--sequence-warning",
    ),
    sequence_operating_points_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_operating_points.csv"),
        "--sequence-operating-points",
    ),
    sequence_frozen_transfer_metrics_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics.csv"),
        "--sequence-frozen-transfer-metrics",
    ),
    sequence_frozen_transfer_warning_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_warning_comparison.csv"),
        "--sequence-frozen-transfer-warning",
    ),
    sequence_frozen_transfer_operating_points_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_operating_points.csv"),
        "--sequence-frozen-transfer-operating-points",
    ),
    sequence_frozen_transfer_seed_summary_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.csv"),
        "--sequence-frozen-transfer-seed-summary",
    ),
    sequence_frozen_transfer_seed_deltas_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_deltas.csv"),
        "--sequence-frozen-transfer-seed-deltas",
    ),
    sequence_brienz_transfer_metrics_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_metrics.csv"),
        "--sequence-brienz-transfer-metrics",
    ),
    sequence_brienz_transfer_warning_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_warning_comparison.csv"),
        "--sequence-brienz-transfer-warning",
    ),
    sequence_brienz_transfer_operating_points_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_operating_points.csv"),
        "--sequence-brienz-transfer-operating-points",
    ),
    sequence_brienz_transfer_seed_summary_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_seed_summary.csv"),
        "--sequence-brienz-transfer-seed-summary",
    ),
    sequence_brienz_transfer_seed_deltas_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_seed_deltas.csv"),
        "--sequence-brienz-transfer-seed-deltas",
    ),
    ensemble_metrics_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ensemble_metrics.csv"),
        "--ensemble-metrics",
    ),
    ensemble_warning_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ensemble_warning_comparison.csv"),
        "--ensemble-warning",
    ),
    ensemble_operating_points_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_ensemble_operating_points.csv"),
        "--ensemble-operating-points",
    ),
    operating_points_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_operating_points.csv"),
        "--operating-points",
    ),
    uncertainty_summary_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_uncertainty_summary.csv"),
        "--uncertainty-summary",
    ),
    label_refinement_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_phase_label_refinement_candidates.csv"),
        "--label-refinement",
    ),
    leakage_control_metrics_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_leakage_control_metrics.csv"),
        "--leakage-control-metrics",
    ),
    leakage_control_warning_path: Path = typer.Option(
        Path("reports/metrics/hollin_hill_leakage_control_warning_comparison.csv"),
        "--leakage-control-warning",
    ),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    brief_output.parent.mkdir(parents=True, exist_ok=True)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    phase = pd.read_csv(phase_summary_path)
    baseline = pd.read_csv(baseline_path)
    ml_metrics = pd.read_csv(ml_metrics_path)
    ml_warning = pd.read_csv(ml_warning_path)
    dl_metrics = pd.read_csv(dl_metrics_path) if dl_metrics_path.exists() else pd.DataFrame()
    dl_warning = pd.read_csv(dl_warning_path) if dl_warning_path.exists() else pd.DataFrame()
    dl_operating = pd.read_csv(dl_operating_points_path) if dl_operating_points_path.exists() else pd.DataFrame()
    sequence_metrics = pd.read_csv(sequence_metrics_path) if sequence_metrics_path.exists() else pd.DataFrame()
    sequence_warning = pd.read_csv(sequence_warning_path) if sequence_warning_path.exists() else pd.DataFrame()
    sequence_operating = (
        pd.read_csv(sequence_operating_points_path)
        if sequence_operating_points_path.exists()
        else pd.DataFrame()
    )
    sequence_frozen_transfer_metrics = (
        pd.read_csv(sequence_frozen_transfer_metrics_path)
        if sequence_frozen_transfer_metrics_path.exists()
        else pd.DataFrame()
    )
    sequence_frozen_transfer_warning = (
        pd.read_csv(sequence_frozen_transfer_warning_path)
        if sequence_frozen_transfer_warning_path.exists()
        else pd.DataFrame()
    )
    sequence_frozen_transfer_operating = (
        pd.read_csv(sequence_frozen_transfer_operating_points_path)
        if sequence_frozen_transfer_operating_points_path.exists()
        else pd.DataFrame()
    )
    sequence_frozen_transfer_seed_summary = (
        pd.read_csv(sequence_frozen_transfer_seed_summary_path)
        if sequence_frozen_transfer_seed_summary_path.exists()
        else pd.DataFrame()
    )
    sequence_frozen_transfer_seed_deltas = (
        pd.read_csv(sequence_frozen_transfer_seed_deltas_path)
        if sequence_frozen_transfer_seed_deltas_path.exists()
        else pd.DataFrame()
    )
    sequence_brienz_transfer_metrics = (
        pd.read_csv(sequence_brienz_transfer_metrics_path)
        if sequence_brienz_transfer_metrics_path.exists()
        else pd.DataFrame()
    )
    sequence_brienz_transfer_warning = (
        pd.read_csv(sequence_brienz_transfer_warning_path)
        if sequence_brienz_transfer_warning_path.exists()
        else pd.DataFrame()
    )
    sequence_brienz_transfer_operating = (
        pd.read_csv(sequence_brienz_transfer_operating_points_path)
        if sequence_brienz_transfer_operating_points_path.exists()
        else pd.DataFrame()
    )
    sequence_brienz_transfer_seed_summary = (
        pd.read_csv(sequence_brienz_transfer_seed_summary_path)
        if sequence_brienz_transfer_seed_summary_path.exists()
        else pd.DataFrame()
    )
    sequence_brienz_transfer_seed_deltas = (
        pd.read_csv(sequence_brienz_transfer_seed_deltas_path)
        if sequence_brienz_transfer_seed_deltas_path.exists()
        else pd.DataFrame()
    )
    ensemble_metrics = pd.read_csv(ensemble_metrics_path) if ensemble_metrics_path.exists() else pd.DataFrame()
    ensemble_warning = pd.read_csv(ensemble_warning_path) if ensemble_warning_path.exists() else pd.DataFrame()
    ensemble_operating = (
        pd.read_csv(ensemble_operating_points_path)
        if ensemble_operating_points_path.exists()
        else pd.DataFrame()
    )
    operating = pd.read_csv(operating_points_path)
    uncertainty = pd.read_csv(uncertainty_summary_path) if uncertainty_summary_path.exists() else pd.DataFrame()
    label_refinement = pd.read_csv(label_refinement_path) if label_refinement_path.exists() else pd.DataFrame()
    leakage_control_metrics = (
        pd.read_csv(leakage_control_metrics_path) if leakage_control_metrics_path.exists() else pd.DataFrame()
    )
    leakage_control_warning = (
        pd.read_csv(leakage_control_warning_path) if leakage_control_warning_path.exists() else pd.DataFrame()
    )

    dataset_table = pd.DataFrame(
        [
            {
                "dataset": metadata["dataset"],
                "start_time": metadata["start_time"],
                "end_time": metadata["end_time"],
                "sample_interval_s": metadata["sample_interval_seconds"],
                "n_sections": metadata["n_srate_sections"],
                "total_channels": metadata["total_srate_channels"],
            }
        ]
    )

    phase_table = phase[
        [
            "phase",
            "start",
            "end",
            "duration_hours",
            "rain_6h_max",
            "saa_eastern_max",
            "risk_score_max",
            "time_under_warning_hours",
        ]
    ].copy()
    for col in ["duration_hours", "rain_6h_max", "saa_eastern_max", "risk_score_max", "time_under_warning_hours"]:
        phase_table[col] = phase_table[col].map(lambda x: _fmt(x, 2))

    baseline_table = baseline[
        [
            "baseline",
            "n_alerts",
            "false_alerts_before_rainfall",
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]
    ].copy()
    for col in [
        "lead_hours_first_watch_to_head_scarp_onset",
        "lead_hours_first_warning_to_rupture",
        "time_under_warning_hours",
    ]:
        baseline_table[col] = baseline_table[col].map(lambda x: _fmt(x, 2))

    ml_table = ml_metrics[ml_metrics["split"] == "test"][
        [
            "feature_set",
            "model",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
            "brier",
        ]
    ].copy()
    for col in ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]:
        ml_table[col] = ml_table[col].map(lambda x: _fmt(x, 3))

    ml_warning_table = ml_warning[
        [
            "feature_set",
            "model",
            "n_alerts",
            "false_alerts_before_rainfall",
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]
    ].copy()
    for col in [
        "lead_hours_first_watch_to_head_scarp_onset",
        "lead_hours_first_warning_to_rupture",
        "time_under_warning_hours",
    ]:
        ml_warning_table[col] = ml_warning_table[col].map(lambda x: _fmt(x, 2))

    dl_table = pd.DataFrame()
    if not dl_metrics.empty:
        dl_table = dl_metrics[dl_metrics["split"] == "test"][
            [
                "feature_set",
                "model",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier",
                "best_epoch",
            ]
        ].copy()
        for col in ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]:
            dl_table[col] = dl_table[col].map(lambda x: _fmt(x, 3))

    dl_warning_table = pd.DataFrame()
    if not dl_warning.empty:
        dl_warning_table = dl_warning[
            [
                "feature_set",
                "model",
                "n_alerts",
                "false_alerts_before_rainfall",
                "lead_hours_first_watch_to_head_scarp_onset",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            dl_warning_table[col] = dl_warning_table[col].map(lambda x: _fmt(x, 2))

    dl_operating_table = pd.DataFrame()
    if not dl_operating.empty:
        dl_operating_table = dl_operating[
            [
                "feature_set",
                "model",
                "watch_threshold",
                "warning_threshold",
                "min_rain_6h_mm",
                "false_alerts_before_rainfall",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "watch_threshold",
            "warning_threshold",
            "min_rain_6h_mm",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            dl_operating_table[col] = dl_operating_table[col].map(lambda x: _fmt(x, 2))

    sequence_table = pd.DataFrame()
    if not sequence_metrics.empty:
        sequence_table = sequence_metrics[sequence_metrics["split"] == "test"][
            [
                "feature_set",
                "model",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier",
                "best_epoch",
            ]
        ].copy()
        for col in ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]:
            sequence_table[col] = sequence_table[col].map(lambda x: _fmt(x, 3))

    sequence_warning_table = pd.DataFrame()
    if not sequence_warning.empty:
        sequence_warning_table = sequence_warning[
            [
                "feature_set",
                "model",
                "n_alerts",
                "false_alerts_before_rainfall",
                "lead_hours_first_watch_to_head_scarp_onset",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            sequence_warning_table[col] = sequence_warning_table[col].map(lambda x: _fmt(x, 2))

    sequence_operating_table = pd.DataFrame()
    if not sequence_operating.empty:
        sequence_operating_table = sequence_operating[
            [
                "feature_set",
                "model",
                "watch_threshold",
                "warning_threshold",
                "min_rain_6h_mm",
                "false_alerts_before_rainfall",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "watch_threshold",
            "warning_threshold",
            "min_rain_6h_mm",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            sequence_operating_table[col] = sequence_operating_table[col].map(lambda x: _fmt(x, 2))

    sequence_frozen_transfer_table = pd.DataFrame()
    if not sequence_frozen_transfer_metrics.empty:
        sequence_frozen_transfer_table = sequence_frozen_transfer_metrics[
            sequence_frozen_transfer_metrics["split"] == "test"
        ][
            [
                "feature_set",
                "model",
                "initialization",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier",
            ]
        ].copy()
        for col in ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]:
            sequence_frozen_transfer_table[col] = sequence_frozen_transfer_table[col].map(lambda x: _fmt(x, 3))

    sequence_frozen_transfer_warning_table = pd.DataFrame()
    if not sequence_frozen_transfer_warning.empty:
        sequence_frozen_transfer_warning_table = sequence_frozen_transfer_warning[
            [
                "feature_set",
                "model",
                "n_alerts",
                "false_alerts_before_rainfall",
                "lead_hours_first_watch_to_head_scarp_onset",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            sequence_frozen_transfer_warning_table[col] = sequence_frozen_transfer_warning_table[col].map(
                lambda x: _fmt(x, 2)
            )

    sequence_frozen_transfer_operating_table = pd.DataFrame()
    if not sequence_frozen_transfer_operating.empty:
        sequence_frozen_transfer_operating_table = sequence_frozen_transfer_operating[
            [
                "feature_set",
                "model",
                "watch_threshold",
                "warning_threshold",
                "min_rain_6h_mm",
                "false_alerts_before_rainfall",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "watch_threshold",
            "warning_threshold",
            "min_rain_6h_mm",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            sequence_frozen_transfer_operating_table[col] = sequence_frozen_transfer_operating_table[col].map(
                lambda x: _fmt(x, 2)
            )

    sequence_frozen_transfer_seed_table = pd.DataFrame()
    if not sequence_frozen_transfer_seed_summary.empty:
        sequence_frozen_transfer_seed_table = sequence_frozen_transfer_seed_summary[
            [
                "initialization",
                "balanced_accuracy_mean",
                "balanced_accuracy_std",
                "f1_mean",
                "f1_std",
                "roc_auc_mean",
                "roc_auc_std",
                "average_precision_mean",
                "average_precision_std",
                "brier_mean",
                "brier_std",
            ]
        ].copy()
        for col in sequence_frozen_transfer_seed_table.columns:
            if col != "initialization":
                sequence_frozen_transfer_seed_table[col] = sequence_frozen_transfer_seed_table[col].map(
                    lambda x: _fmt(x, 3)
                )

    sequence_frozen_transfer_delta_table = pd.DataFrame()
    if not sequence_frozen_transfer_seed_deltas.empty:
        sequence_frozen_transfer_delta_table = sequence_frozen_transfer_seed_deltas.copy()
        for col in sequence_frozen_transfer_delta_table.columns:
            if col != "seed":
                sequence_frozen_transfer_delta_table[col] = sequence_frozen_transfer_delta_table[col].map(
                    lambda x: _fmt(x, 3)
                )

    sequence_brienz_transfer_table = pd.DataFrame()
    if not sequence_brienz_transfer_metrics.empty:
        sequence_brienz_transfer_table = sequence_brienz_transfer_metrics[
            sequence_brienz_transfer_metrics["split"] == "test"
        ][
            [
                "feature_set",
                "model",
                "initialization",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier",
            ]
        ].copy()
        for col in ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]:
            sequence_brienz_transfer_table[col] = sequence_brienz_transfer_table[col].map(lambda x: _fmt(x, 3))

    sequence_brienz_transfer_warning_table = pd.DataFrame()
    if not sequence_brienz_transfer_warning.empty:
        sequence_brienz_transfer_warning_table = sequence_brienz_transfer_warning[
            [
                "feature_set",
                "model",
                "n_alerts",
                "false_alerts_before_rainfall",
                "lead_hours_first_watch_to_head_scarp_onset",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            sequence_brienz_transfer_warning_table[col] = sequence_brienz_transfer_warning_table[col].map(
                lambda x: _fmt(x, 2)
            )

    sequence_brienz_transfer_operating_table = pd.DataFrame()
    if not sequence_brienz_transfer_operating.empty:
        sequence_brienz_transfer_operating_table = sequence_brienz_transfer_operating[
            [
                "feature_set",
                "model",
                "watch_threshold",
                "warning_threshold",
                "min_rain_6h_mm",
                "false_alerts_before_rainfall",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "watch_threshold",
            "warning_threshold",
            "min_rain_6h_mm",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            sequence_brienz_transfer_operating_table[col] = sequence_brienz_transfer_operating_table[col].map(
                lambda x: _fmt(x, 2)
            )

    sequence_brienz_transfer_seed_table = pd.DataFrame()
    if not sequence_brienz_transfer_seed_summary.empty:
        sequence_brienz_transfer_seed_table = sequence_brienz_transfer_seed_summary[
            [
                "initialization",
                "balanced_accuracy_mean",
                "balanced_accuracy_std",
                "f1_mean",
                "f1_std",
                "roc_auc_mean",
                "roc_auc_std",
                "average_precision_mean",
                "average_precision_std",
                "brier_mean",
                "brier_std",
            ]
        ].copy()
        for col in sequence_brienz_transfer_seed_table.columns:
            if col != "initialization":
                sequence_brienz_transfer_seed_table[col] = sequence_brienz_transfer_seed_table[col].map(
                    lambda x: _fmt(x, 3)
                )

    sequence_brienz_transfer_delta_table = pd.DataFrame()
    if not sequence_brienz_transfer_seed_deltas.empty:
        sequence_brienz_transfer_delta_table = sequence_brienz_transfer_seed_deltas.copy()
        for col in sequence_brienz_transfer_delta_table.columns:
            if col != "seed":
                sequence_brienz_transfer_delta_table[col] = sequence_brienz_transfer_delta_table[col].map(
                    lambda x: _fmt(x, 3)
                )

    ensemble_table = pd.DataFrame()
    if not ensemble_metrics.empty:
        ensemble_table = ensemble_metrics[ensemble_metrics["split"] == "test"][
            [
                "feature_set",
                "model",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier",
            ]
        ].copy()
        for col in ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]:
            ensemble_table[col] = ensemble_table[col].map(lambda x: _fmt(x, 3))

    ensemble_warning_table = pd.DataFrame()
    if not ensemble_warning.empty:
        ensemble_warning_table = ensemble_warning[
            [
                "feature_set",
                "model",
                "n_alerts",
                "false_alerts_before_rainfall",
                "lead_hours_first_watch_to_head_scarp_onset",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            ensemble_warning_table[col] = ensemble_warning_table[col].map(lambda x: _fmt(x, 2))

    ensemble_operating_table = pd.DataFrame()
    if not ensemble_operating.empty:
        ensemble_operating_table = ensemble_operating[
            [
                "feature_set",
                "model",
                "watch_threshold",
                "warning_threshold",
                "min_rain_6h_mm",
                "false_alerts_before_rainfall",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "watch_threshold",
            "warning_threshold",
            "min_rain_6h_mm",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            ensemble_operating_table[col] = ensemble_operating_table[col].map(lambda x: _fmt(x, 2))

    operating_table = operating[
        [
            "method",
            "watch_threshold",
            "warning_threshold",
            "min_rain_6h_mm",
            "false_alerts_before_rainfall",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]
    ].copy()
    for col in ["watch_threshold", "warning_threshold", "min_rain_6h_mm", "lead_hours_first_warning_to_rupture", "time_under_warning_hours"]:
        operating_table[col] = operating_table[col].map(lambda x: _fmt(x, 2))

    uncertainty_table = pd.DataFrame()
    if not uncertainty.empty:
        uncertainty_table = uncertainty[
            (uncertainty["metric"] == "lead_hours_first_warning_to_rupture")
            & uncertainty["method"].isin(
                [
                    "das_rain_gated",
                    "baseline_das_rain",
                    "ml_das_only_hist_gradient_boosting",
                    "ml_das_rain_logistic_regression",
                ]
            )
        ][
            [
                "analysis",
                "analysis_group",
                "method",
                "n",
                "estimate",
                "q025",
                "q500",
                "q975",
            ]
        ].copy()
        for col in ["estimate", "q025", "q500", "q975"]:
            uncertainty_table[col] = uncertainty_table[col].map(lambda x: _fmt(x, 2))

    label_refinement_table = pd.DataFrame()
    if not label_refinement.empty:
        label_refinement_table = label_refinement[
            [
                "candidate_id",
                "target_event",
                "candidate_time",
                "accepted_time",
                "offset_hours_candidate_minus_accepted",
                "confidence",
            ]
        ].copy()
        label_refinement_table["offset_hours_candidate_minus_accepted"] = label_refinement_table[
            "offset_hours_candidate_minus_accepted"
        ].map(lambda x: _fmt(x, 2))

    leakage_control_table = pd.DataFrame()
    if not leakage_control_metrics.empty:
        leakage_control_table = leakage_control_metrics[leakage_control_metrics["split"] == "test"][
            [
                "feature_set",
                "model",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier",
            ]
        ].copy()
        for col in ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]:
            leakage_control_table[col] = leakage_control_table[col].map(lambda x: _fmt(x, 3))

    leakage_control_warning_table = pd.DataFrame()
    if not leakage_control_warning.empty:
        leakage_control_warning_table = leakage_control_warning[
            [
                "feature_set",
                "model",
                "watch_threshold",
                "warning_threshold",
                "min_rain_6h_mm",
                "n_alerts",
                "false_alerts_before_rainfall",
                "lead_hours_first_watch_to_head_scarp_onset",
                "lead_hours_first_warning_to_rupture",
                "time_under_warning_hours",
            ]
        ].copy()
        for col in [
            "watch_threshold",
            "warning_threshold",
            "min_rain_6h_mm",
            "lead_hours_first_watch_to_head_scarp_onset",
            "lead_hours_first_warning_to_rupture",
            "time_under_warning_hours",
        ]:
            leakage_control_warning_table[col] = leakage_control_warning_table[col].map(lambda x: _fmt(x, 2))

    tables = {
        "table_1_dataset_summary.csv": dataset_table,
        "table_2_phase_summary.csv": phase_table,
        "table_3_baseline_warning_comparison.csv": baseline_table,
        "table_4_ml_classification_metrics.csv": ml_table,
        "table_5_ml_warning_replay.csv": ml_warning_table,
        "table_6_operating_points.csv": operating_table,
    }
    if not uncertainty_table.empty:
        tables["table_7_warning_uncertainty.csv"] = uncertainty_table
    if not label_refinement_table.empty:
        tables["table_8_label_refinement_candidates.csv"] = label_refinement_table
    if not dl_table.empty:
        tables["table_9_dl_classification_metrics.csv"] = dl_table
    if not dl_warning_table.empty:
        tables["table_10_dl_warning_replay.csv"] = dl_warning_table
    if not dl_operating_table.empty:
        tables["table_11_dl_operating_points.csv"] = dl_operating_table
    if not sequence_table.empty:
        tables["table_12_sequence_classification_metrics.csv"] = sequence_table
    if not sequence_warning_table.empty:
        tables["table_13_sequence_warning_replay.csv"] = sequence_warning_table
    if not sequence_operating_table.empty:
        tables["table_14_sequence_operating_points.csv"] = sequence_operating_table
    if not ensemble_table.empty:
        tables["table_15_ensemble_classification_metrics.csv"] = ensemble_table
    if not ensemble_warning_table.empty:
        tables["table_16_ensemble_warning_replay.csv"] = ensemble_warning_table
    if not ensemble_operating_table.empty:
        tables["table_17_ensemble_operating_points.csv"] = ensemble_operating_table
    if not sequence_frozen_transfer_table.empty:
        tables["table_18_sequence_frozen_transfer_metrics.csv"] = sequence_frozen_transfer_table
    if not sequence_frozen_transfer_warning_table.empty:
        tables["table_19_sequence_frozen_transfer_warning_replay.csv"] = sequence_frozen_transfer_warning_table
    if not sequence_frozen_transfer_operating_table.empty:
        tables["table_20_sequence_frozen_transfer_operating_points.csv"] = sequence_frozen_transfer_operating_table
    if not sequence_frozen_transfer_seed_table.empty:
        tables["table_21_sequence_frozen_transfer_seed_summary.csv"] = sequence_frozen_transfer_seed_table
    if not sequence_frozen_transfer_delta_table.empty:
        tables["table_22_sequence_frozen_transfer_seed_deltas.csv"] = sequence_frozen_transfer_delta_table
    if not sequence_brienz_transfer_table.empty:
        tables["table_23_sequence_end_to_end_transfer_metrics.csv"] = sequence_brienz_transfer_table
    if not sequence_brienz_transfer_warning_table.empty:
        tables["table_24_sequence_end_to_end_transfer_warning_replay.csv"] = sequence_brienz_transfer_warning_table
    if not sequence_brienz_transfer_operating_table.empty:
        tables["table_25_sequence_end_to_end_transfer_operating_points.csv"] = sequence_brienz_transfer_operating_table
    if not sequence_brienz_transfer_seed_table.empty:
        tables["table_26_sequence_end_to_end_transfer_seed_summary.csv"] = sequence_brienz_transfer_seed_table
    if not sequence_brienz_transfer_delta_table.empty:
        tables["table_27_sequence_end_to_end_transfer_seed_deltas.csv"] = sequence_brienz_transfer_delta_table
    if not leakage_control_table.empty:
        tables["table_28_leakage_control_classification_metrics.csv"] = leakage_control_table
    if not leakage_control_warning_table.empty:
        tables["table_29_leakage_control_warning_replay.csv"] = leakage_control_warning_table
    for name, table in tables.items():
        table.to_csv(output_dir / name, index=False)

    best_baseline = baseline[baseline["baseline"] == "das_rain_gated"].iloc[0]
    best_operating = operating[operating["method"] == "baseline_das_rain"].iloc[0]
    lines = [
        "# Hollin Hill Accepted-Label Results Brief",
        "",
        "Phase-label review status: accepted for the current benchmark on 2026-07-02.",
        "",
        "## Dataset",
        "",
        _markdown_table(dataset_table),
        "",
        "## Accepted Phase Summary",
        "",
        _markdown_table(phase_table),
        "",
        "## Baseline Warning Comparison",
        "",
        _markdown_table(baseline_table),
        "",
        "Key baseline result: the DAS + rainfall-gated baseline produced "
        f"{int(best_baseline['n_alerts'])} alerts, "
        f"{int(best_baseline['false_alerts_before_rainfall'])} pre-rainfall false alerts, "
        f"{_fmt(best_baseline['lead_hours_first_watch_to_head_scarp_onset'], 2)} h WATCH lead to head-scarp onset, "
        f"and {_fmt(best_baseline['lead_hours_first_warning_to_rupture'], 2)} h WARNING lead to rupture triggering.",
        "",
    ]
    if not leakage_control_table.empty:
        lines.extend(
            [
                "## Leakage And Event-Clock Controls",
                "",
                _markdown_table(leakage_control_table),
                "",
                "These controls test whether rainfall chronology or the event clock can explain "
                "the held-out-section labels. The rainfall-only control is intentionally treated "
                "as a hard negative control for overclaiming DAS-rain fusion: if rainfall alone is "
                "competitive, hybrid AI scores cannot be presented as DAS-only prediction evidence.",
                "",
            ]
        )
    if not leakage_control_warning_table.empty:
        lines.extend(
            [
                "## Leakage-Control Warning Replay",
                "",
                _markdown_table(leakage_control_warning_table),
                "",
            ]
        )
    lines.extend(
        [
            "## Classical ML Classification",
            "",
            _markdown_table(ml_table),
            "",
            "## ML Warning Replay",
            "",
            _markdown_table(ml_warning_table),
            "",
        ]
    )
    if not dl_table.empty:
        lines.extend(
            [
                "## Deep Learning Classification",
                "",
                _markdown_table(dl_table),
                "",
            ]
        )
    if not dl_warning_table.empty:
        lines.extend(
            [
                "## Deep Learning Warning Replay",
                "",
                _markdown_table(dl_warning_table),
                "",
                "The DL models use real Hollin Hill strain-rate waterfall tensors. They are "
                "section-held-out real-data experiments, not synthetic demonstrations and not "
                "independent event/site validation.",
                "",
            ]
        )
    if not dl_operating_table.empty:
        lines.extend(
            [
                "## Deep Learning Operating Points",
                "",
                _markdown_table(dl_operating_table),
                "",
                "These operating points are selected from a DL threshold grid with zero "
                "pre-rainfall false alerts and positive WARNING lead where possible.",
                "",
            ]
        )
    if not sequence_table.empty:
        lines.extend(
            [
                "## Temporal Sequence Classification",
                "",
                _markdown_table(sequence_table),
                "",
            ]
        )
    if not sequence_warning_table.empty:
        lines.extend(
            [
                "## Temporal Sequence Warning Replay",
                "",
                _markdown_table(sequence_warning_table),
                "",
                "The temporal sequence models use consecutive real Hollin Hill DAS tensor windows "
                "to test whether warning performance improves when short-term slope evolution is "
                "modeled explicitly.",
                "",
            ]
        )
    if not sequence_operating_table.empty:
        lines.extend(
            [
                "## Temporal Sequence Operating Points",
                "",
                _markdown_table(sequence_operating_table),
                "",
            ]
        )
    if not ensemble_table.empty:
        lines.extend(
            [
                "## Calibrated Ensemble Classification",
                "",
                _markdown_table(ensemble_table),
                "",
            ]
        )
    if not ensemble_warning_table.empty:
        lines.extend(
            [
                "## Calibrated Ensemble Warning Replay",
                "",
                _markdown_table(ensemble_warning_table),
                "",
                "The ensemble comparison tests whether transparent ML, CNN, and temporal "
                "sequence probabilities provide complementary warning information on the "
                "held-out section. Perfect stacked classification should be treated as "
                "single-event retrospective evidence, not independent operational proof.",
                "",
            ]
        )
    if not ensemble_operating_table.empty:
        lines.extend(
            [
                "## Calibrated Ensemble Operating Points",
                "",
                _markdown_table(ensemble_operating_table),
                "",
            ]
        )
    if not sequence_frozen_transfer_table.empty:
        lines.extend(
            [
                "## Frozen Brienz Temporal Transfer Classification",
                "",
                _markdown_table(sequence_frozen_transfer_table),
                "",
            ]
        )
    if not sequence_frozen_transfer_warning_table.empty:
        lines.extend(
            [
                "## Frozen Brienz Temporal Transfer Warning Replay",
                "",
                _markdown_table(sequence_frozen_transfer_warning_table),
                "",
            ]
        )
    if not sequence_frozen_transfer_operating_table.empty:
        lines.extend(
            [
                "## Frozen Brienz Temporal Transfer Operating Points",
                "",
                _markdown_table(sequence_frozen_transfer_operating_table),
                "",
            ]
        )
    if not sequence_frozen_transfer_seed_table.empty:
        lines.extend(
            [
                "## Frozen Brienz Temporal Transfer Seed Summary",
                "",
                _markdown_table(sequence_frozen_transfer_seed_table),
                "",
                "This is a frozen-encoder representation-transfer ablation. It supports "
                "cross-site DAS representation learning, not operational external warning validation.",
                "",
            ]
        )
    if not sequence_frozen_transfer_delta_table.empty:
        lines.extend(
            [
                "## Frozen Brienz Temporal Transfer Seed Deltas",
                "",
                _markdown_table(sequence_frozen_transfer_delta_table),
                "",
            ]
        )
    if not sequence_brienz_transfer_table.empty:
        lines.extend(
            [
                "## End-To-End Brienz Temporal Transfer Classification",
                "",
                _markdown_table(sequence_brienz_transfer_table),
                "",
            ]
        )
    if not sequence_brienz_transfer_warning_table.empty:
        lines.extend(
            [
                "## End-To-End Brienz Temporal Transfer Warning Replay",
                "",
                _markdown_table(sequence_brienz_transfer_warning_table),
                "",
            ]
        )
    if not sequence_brienz_transfer_operating_table.empty:
        lines.extend(
            [
                "## End-To-End Brienz Temporal Transfer Operating Points",
                "",
                _markdown_table(sequence_brienz_transfer_operating_table),
                "",
            ]
        )
    if not sequence_brienz_transfer_seed_table.empty:
        lines.extend(
            [
                "## End-To-End Brienz Temporal Transfer Seed Summary",
                "",
                _markdown_table(sequence_brienz_transfer_seed_table),
                "",
                "End-to-end temporal transfer is model-dependent: it improves the rainfall-fused "
                "residual CNN-GRU across three seeds, while the DAS-only end-to-end seed-42 run "
                "is weaker than scratch. This should be presented as nuanced transfer evidence.",
                "",
            ]
        )
    if not sequence_brienz_transfer_delta_table.empty:
        lines.extend(
            [
                "## End-To-End Brienz Temporal Transfer Seed Deltas",
                "",
                _markdown_table(sequence_brienz_transfer_delta_table),
                "",
            ]
        )
    lines.extend(
        [
        "## Operating Points",
        "",
        _markdown_table(operating_table),
        "",
        "Recommended transparent baseline operating point: "
        f"WATCH={_fmt(best_operating['watch_threshold'], 2)}, "
        f"WARNING={_fmt(best_operating['warning_threshold'], 2)}, "
        f"rain gate={_fmt(best_operating['min_rain_6h_mm'], 2)} mm / 6h, "
        f"WARNING lead={_fmt(best_operating['lead_hours_first_warning_to_rupture'], 2)} h, "
        f"time under WARNING={_fmt(best_operating['time_under_warning_hours'], 2)} h.",
        "",
        ]
    )
    if not uncertainty_table.empty:
        lines.extend(
            [
                "## Warning Robustness",
                "",
                _markdown_table(uncertainty_table),
                "",
                "These intervals are sensitivity intervals under approximate event-label timing "
                "and threshold-grid choices. They are not independent multi-event confidence intervals.",
                "",
            ]
        )
    if not label_refinement_table.empty:
        lines.extend(
            [
                "## Phase Label Refinement Audit",
                "",
                _markdown_table(label_refinement_table),
                "",
                "These candidate times are diagnostic evidence for label review. They do not "
                "replace the accepted phase labels until the reference sequence figures are "
                "reproduced and reviewed.",
                "",
            ]
        )
    lines.extend(
        [
            "## Caution For Manuscript",
            "",
            "The labels are approximate literature-derived phase intervals. The ML split is section-held-out, "
            "not independent event-held-out validation. DAS + rainfall models perform very strongly because rainfall "
            "history is highly coupled to this single event's phase progression. Claims should therefore emphasize "
            "retrospective warning simulation and benchmark methodology, not operational generalization.",
            "",
        ]
    )
    brief_output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote paper tables to: {output_dir}")
    print(f"Wrote results brief: {brief_output}")


if __name__ == "__main__":
    app()
