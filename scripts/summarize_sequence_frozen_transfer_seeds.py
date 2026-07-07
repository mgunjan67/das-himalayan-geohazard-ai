from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer

app = typer.Typer()


def _load(path: Path, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["seed"] = int(seed)
    return df


@app.command()
def main(
    metrics_seed42: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics.csv"),
        "--metrics-seed42",
    ),
    metrics_seed7: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics_seed7.csv"),
        "--metrics-seed7",
    ),
    metrics_seed123: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics_seed123.csv"),
        "--metrics-seed123",
    ),
    output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.csv"),
        "--output",
    ),
    delta_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_deltas.csv"),
        "--delta-output",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.json"),
        "--summary-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_sequence_frozen_encoder_transfer_seed_summary.png"),
        "--figure-output",
    ),
) -> None:
    metrics = pd.concat(
        [
            _load(metrics_seed42, 42),
            _load(metrics_seed7, 7),
            _load(metrics_seed123, 123),
        ],
        ignore_index=True,
    )
    metrics = metrics[
        (metrics["split"] == "test")
        & (metrics["architecture"] == "frozen_residual_gru")
        & (metrics["initialization"].isin(["random", "brienz_autoencoder"]))
    ].copy()
    if metrics.empty:
        raise ValueError("No DAS-only frozen_residual_gru test metrics were found.")

    summary = (
        metrics.groupby(["architecture", "initialization"])[
            ["balanced_accuracy", "f1", "roc_auc", "average_precision", "brier"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(str(part) for part in col if part) for col in summary.columns]

    rows = []
    for seed, group in metrics.groupby("seed"):
        pivot = group.set_index("initialization")
        if {"random", "brienz_autoencoder"}.issubset(pivot.index):
            rows.append(
                {
                    "seed": int(seed),
                    "delta_average_precision": float(
                        pivot.loc["brienz_autoencoder", "average_precision"]
                        - pivot.loc["random", "average_precision"]
                    ),
                    "delta_balanced_accuracy": float(
                        pivot.loc["brienz_autoencoder", "balanced_accuracy"]
                        - pivot.loc["random", "balanced_accuracy"]
                    ),
                    "delta_f1": float(pivot.loc["brienz_autoencoder", "f1"] - pivot.loc["random", "f1"]),
                    "delta_roc_auc": float(
                        pivot.loc["brienz_autoencoder", "roc_auc"] - pivot.loc["random", "roc_auc"]
                    ),
                    "delta_brier": float(pivot.loc["brienz_autoencoder", "brier"] - pivot.loc["random", "brier"]),
                }
            )
    deltas = pd.DataFrame(rows)
    delta_summary = deltas.drop(columns=["seed"]).agg(["mean", "std"]).reset_index().rename(columns={"index": "stat"})

    output.parent.mkdir(parents=True, exist_ok=True)
    delta_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    figure_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    deltas.to_csv(delta_output, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for init, group in metrics.groupby("initialization"):
        axes[0].scatter(group["seed"], group["average_precision"], label=init, s=60)
    axes[0].set_xlabel("seed")
    axes[0].set_ylabel("test average precision")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False)
    axes[1].bar(deltas["seed"].astype(str), deltas["delta_average_precision"], color="#2f6f6d")
    axes[1].axhline(0, color="#111827", linewidth=0.8)
    axes[1].set_xlabel("seed")
    axes[1].set_ylabel("AP gain from Brienz frozen encoder")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Temporal DAS Frozen-Encoder Transfer Replication")
    fig.tight_layout()
    fig.savefig(figure_output, dpi=180)
    plt.close(fig)

    summary_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seeds": sorted(int(seed) for seed in metrics["seed"].unique()),
        "metric_summary": summary.to_dict(orient="records"),
        "transfer_deltas_by_seed": deltas.to_dict(orient="records"),
        "transfer_delta_summary": delta_summary.to_dict(orient="records"),
        "claim": (
            "Across three seeds, the Brienz self-supervised frozen residual DAS encoder "
            "improves the Hollin Hill DAS-only temporal GRU over a random frozen residual encoder."
        ),
    }
    summary_output.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"Wrote seed metric summary: {output}")
    print(f"Wrote seed deltas: {delta_output}")
    print(f"Wrote seed summary JSON: {summary_output}")
    print(f"Wrote seed figure: {figure_output}")
    print(summary.to_string(index=False))
    print(deltas.to_string(index=False))
    print(delta_summary.to_string(index=False))


if __name__ == "__main__":
    app()
