from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import typer
import yaml

app = typer.Typer(add_completion=False)


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


@app.command()
def main(
    config_path: Path = typer.Option(
        Path("configs/engineering_geology_revision.yaml"), "--config"
    ),
    output_root: Path = typer.Option(
        Path("reports/engineering_geology"), "--output-root"
    ),
    processed_root: Path = typer.Option(
        Path("data/processed/engineering_geology"), "--processed-root"
    ),
    checkpoint_root: Path = typer.Option(
        Path("models/checkpoints/engineering_geology_normalization"),
        "--checkpoint-root",
    ),
    reuse_tensors: bool = typer.Option(False, "--reuse-tensors"),
) -> None:
    """Retrain the Hollin section stress test with train-section normalization."""

    output_root.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    base = processed_root / "hollin_train_section_normalized_dl_windows.npz"
    base_metadata = processed_root / "hollin_train_section_normalized_dl_metadata.csv"
    base_summary = processed_root / "hollin_train_section_normalized_dl_summary.json"
    sequence = processed_root / "hollin_train_section_normalized_sequences.npz"
    sequence_metadata = processed_root / "hollin_train_section_normalized_sequences.csv"
    sequence_summary = processed_root / "hollin_train_section_normalized_sequences.json"
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    seeds = [int(value) for value in config["hollin_hill"]["normalization_sensitivity_seeds"]]

    if not reuse_tensors:
        _run(
        [
            python,
            "scripts/make_hollin_hill_dl_windows.py",
            "--output",
            str(base),
            "--metadata-output",
            str(base_metadata),
            "--summary-output",
            str(base_summary),
            "--normalization-mode",
            "training_sections_pooled",
            "--normalization-fit-sections",
            "1,2,3,4",
        ]
        )
        _run(
        [
            python,
            "scripts/make_hollin_hill_sequence_dataset.py",
            "--base-dataset",
            str(base),
            "--output",
            str(sequence),
            "--metadata-output",
            str(sequence_metadata),
            "--summary-output",
            str(sequence_summary),
        ]
        )
    elif not base.exists() or not sequence.exists():
        raise FileNotFoundError("Transferred-normalization tensors are unavailable for reuse.")

    modes = {
        "section_specific": (
            Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"),
            Path("data/processed/hollin_hill/sequence_windows_30min.npz"),
            True,
        ),
        "training_sections_pooled": (base, sequence, False),
    }
    rows: list[pd.DataFrame] = []
    for mode, (mode_base, mode_sequence, heldout_calibration) in modes.items():
        for seed in seeds:
            stem = f"hollin_normalization_{mode}_seed_{seed}"
            metrics = output_root / f"{stem}_metrics.csv"
            _run(
                [
                    python,
                    "scripts/train_hollin_hill_sequence_model.py",
                    "--base-dataset",
                    str(mode_base),
                    "--sequence-dataset",
                    str(mode_sequence),
                    "--output-dir",
                    str(checkpoint_root / mode / f"seed_{seed}"),
                    "--metrics-output",
                    str(metrics),
                    "--predictions-output",
                    str(output_root / f"{stem}_predictions.csv"),
                    "--history-output",
                    str(output_root / f"{stem}_history.csv"),
                    "--summary-output",
                    str(output_root / f"{stem}_summary.json"),
                    "--figure-output",
                    str(output_root / f"{stem}_training.png"),
                    "--random-seed",
                    str(seed),
                ]
            )
            frame = pd.read_csv(metrics)
            selected = frame[frame["split"] == "test"].copy()
            selected["seed"] = seed
            selected["normalization"] = mode
            selected["normalization_fit_sections"] = (
                "each_section_including_test" if heldout_calibration else "1|2|3|4"
            )
            selected["uses_heldout_section_pre_event_values"] = heldout_calibration
            selected["estimand_label"] = "same_event_cross_section_phase_reconstruction"
            rows.append(selected)
    comparison = pd.concat(rows, ignore_index=True)
    comparison_path = output_root / "hollin_normalization_transfer_sensitivity.csv"
    comparison.to_csv(comparison_path, index=False)
    metrics_to_compare = ["balanced_accuracy", "average_precision", "recall", "brier"]
    pivot = comparison.pivot_table(
        index=["seed", "model"], columns="normalization", values=metrics_to_compare
    )
    difference_rows = []
    for (seed, model), row in pivot.iterrows():
        item = {"seed": int(seed), "model": model}
        for metric in metrics_to_compare:
            item[f"{metric}_transferred_minus_section_specific"] = float(
                row[(metric, "training_sections_pooled")]
                - row[(metric, "section_specific")]
            )
        difference_rows.append(item)
    differences = pd.DataFrame(difference_rows)
    differences_path = output_root / "hollin_normalization_transfer_paired_differences.csv"
    differences.to_csv(differences_path, index=False)
    summary = {
        "comparison": str(comparison_path),
        "paired_differences": str(differences_path),
        "paired_seeds": seeds,
        "normalization_fit_sections": [1, 2, 3, 4],
        "held_out_section": 6,
        "validation_section": 5,
        "same_architecture_hyperparameters_and_seed": True,
        "same_device_within_each_paired_seed": bool(
            comparison.groupby(["seed", "model"])["device"].nunique().eq(1).all()
        ),
        "claim_boundary": (
            "This is a normalization sensitivity within one event and does not create "
            "future-event or cross-site evidence."
        ),
    }
    summary_path = output_root / "hollin_normalization_transfer_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False))
    print(differences.to_string(index=False))
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    app()
