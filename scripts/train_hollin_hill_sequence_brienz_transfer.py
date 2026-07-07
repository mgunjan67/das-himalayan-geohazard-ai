from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import typer
from torch import nn
from torch.utils.data import DataLoader

from das_geohazard.models_dl import detect_device
from train_hollin_hill_brienz_transfer import _pretrain_encoder
from train_hollin_hill_dl import ResidualWaterfallCNN
from train_hollin_hill_sequence_model import (
    SequenceTensorDataset,
    _metrics,
    _parse_sections,
    _predict,
    _set_seed,
)

app = typer.Typer()


MODEL_SPECS: dict[str, dict[str, bool]] = {
    "residual_sequence_cnn_gru": {"use_rain": False},
    "residual_sequence_cnn_gru_rain": {"use_rain": True},
}


class ResidualTemporalAttentionCNNGRU(nn.Module):
    def __init__(self, rain_dim: int = 0, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.rain_dim = rain_dim
        self.frame_encoder = ResidualWaterfallCNN(rain_dim=0).encoder
        self.temporal = nn.GRU(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        if rain_dim:
            self.rain_encoder = nn.Sequential(
                nn.Linear(rain_dim, 16),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_in = hidden_dim + 16
        else:
            self.rain_encoder = None
            head_in = hidden_dim
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 40),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(40, 1),
        )

    def forward(self, x: torch.Tensor, rain: torch.Tensor | None = None) -> torch.Tensor:
        batch, steps, channels, height, width = x.shape
        encoded = self.frame_encoder(x.reshape(batch * steps, channels, height, width)).flatten(1)
        encoded = encoded.reshape(batch, steps, -1)
        temporal, _ = self.temporal(encoded)
        weights = torch.softmax(self.attention(temporal), dim=1)
        pooled = torch.sum(weights * temporal, dim=1)
        if self.rain_encoder is not None:
            if rain is None:
                raise ValueError("rain features are required for this model")
            pooled = torch.cat([pooled, self.rain_encoder(rain)], dim=1)
        return self.head(pooled).squeeze(1)


@dataclass
class TrainResult:
    model: nn.Module
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_average_precision: float


def _parse_models(value: str) -> list[str]:
    requested = [part.strip() for part in value.split(",") if part.strip()]
    if not requested:
        raise ValueError("At least one model is required.")
    unknown = sorted(set(requested) - set(MODEL_SPECS))
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Available: {sorted(MODEL_SPECS)}")
    return requested


def _load_encoder_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "encoder_state_dict" in checkpoint:
        state = checkpoint["encoder_state_dict"]
    else:
        state = checkpoint
    if not isinstance(state, dict):
        raise ValueError(f"Could not load an encoder state dict from {path}")
    return state


def _evaluate_loss(
    model: nn.Module,
    dataset: SequenceTensorDataset,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
) -> float:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total = 0
    model.eval()
    with torch.no_grad():
        for xb, rb, yb in loader:
            xb = xb.to(device)
            rb = rb.to(device)
            yb = yb.to(device)
            loss = criterion(model(xb, rb), yb)
            total_loss += float(loss.item()) * len(xb)
            total += len(xb)
    return total_loss / max(total, 1)


def _make_model(use_rain: bool, rain_dim: int, hidden_dim: int) -> ResidualTemporalAttentionCNNGRU:
    return ResidualTemporalAttentionCNNGRU(
        rain_dim=rain_dim if use_rain else 0,
        hidden_dim=hidden_dim,
    )


def _set_frame_encoder_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in model.frame_encoder.parameters():
        parameter.requires_grad = trainable


def _train_model(
    x: np.ndarray,
    sequence_indices: np.ndarray,
    rain: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    use_rain: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    random_seed: int,
    hidden_dim: int,
    encoder_state: dict[str, torch.Tensor] | None,
    freeze_encoder_epochs: int,
) -> TrainResult:
    _set_seed(random_seed)
    device = detect_device()
    train_dataset = SequenceTensorDataset(x, sequence_indices, rain, y, train_idx, use_rain=use_rain)
    val_dataset = SequenceTensorDataset(x, sequence_indices, rain, y, val_idx, use_rain=use_rain)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    model = _make_model(use_rain=use_rain, rain_dim=rain.shape[1], hidden_dim=hidden_dim).to(device)
    if encoder_state is not None:
        model.frame_encoder.load_state_dict(encoder_state, strict=True)

    y_train = y[train_idx]
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = deepcopy(model.state_dict())
    best_score = -np.inf
    best_ap = -np.inf
    best_epoch = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        if encoder_state is not None and freeze_encoder_epochs > 0:
            _set_frame_encoder_trainable(model, epoch > freeze_encoder_epochs)

        model.train()
        total_loss = 0.0
        total = 0
        for xb, rb, yb in train_loader:
            xb = xb.to(device)
            rb = rb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb, rb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total += len(xb)

        train_loss = total_loss / max(total, 1)
        val_loss = _evaluate_loss(model, val_dataset, criterion, device, batch_size)
        val_prob = _predict(model, val_dataset, device, batch_size)
        val_metrics = _metrics(y[val_idx], val_prob)
        ap = val_metrics["average_precision"]
        score = ap if np.isfinite(ap) else val_metrics["f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "validation_average_precision": ap,
                "validation_roc_auc": val_metrics["roc_auc"],
                "validation_f1": val_metrics["f1"],
                "validation_brier": val_metrics["brier"],
                "frame_encoder_trainable": float(all(p.requires_grad for p in model.frame_encoder.parameters())),
            }
        )
        if score > best_score:
            best_score = score
            best_ap = ap
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    _set_frame_encoder_trainable(model, True)
    model.load_state_dict(best_state)
    return TrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_average_precision=float(best_ap),
    )


def _plot_transfer(metrics: pd.DataFrame, history: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    test = metrics[metrics["split"] == "test"].copy()
    labels = [f"{row.architecture}\n{row.initialization}" for row in test.itertuples()]
    axes[0].bar(np.arange(len(test)), test["average_precision"], color="#2f6f6d")
    axes[0].set_xticks(np.arange(len(test)), labels, rotation=30, ha="right")
    axes[0].set_ylabel("test average precision")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, axis="y", alpha=0.25)
    for key, group in history.groupby(["architecture", "initialization"]):
        axes[1].plot(
            group["epoch"],
            group["validation_average_precision"],
            marker="o",
            label=f"{key[0]} {key[1]}",
        )
    axes[1].set_xlabel("fine-tuning epoch")
    axes[1].set_ylabel("validation average precision")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Brienz-to-Hollin Temporal DAS Encoder Transfer")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


@app.command()
def main(
    sequence_dataset: Path = typer.Option(
        Path("data/processed/hollin_hill/sequence_windows_30min.npz"),
        "--sequence-dataset",
    ),
    base_dataset: Path = typer.Option(
        Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"),
        "--base-dataset",
    ),
    brienz_dataset: Path = typer.Option(
        Path("data/processed/brienz_envidat/raw_waterfall_tensors_300s.npz"),
        "--brienz-dataset",
    ),
    pretrained_encoder: Path = typer.Option(
        Path("models/checkpoints/hollin_hill_brienz_transfer/residual_cnn_brienz_autoencoder_encoder.pt"),
        "--pretrained-encoder",
    ),
    output_dir: Path = typer.Option(
        Path("models/checkpoints/hollin_hill_sequence_brienz_transfer"),
        "--output-dir",
    ),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_metrics.csv"),
        "--metrics-output",
    ),
    predictions_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_predictions.csv"),
        "--predictions-output",
    ),
    history_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_history.csv"),
        "--history-output",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_brienz_transfer_summary.json"),
        "--summary-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_sequence_brienz_transfer_summary.png"),
        "--figure-output",
    ),
    train_sections: str = typer.Option("1,2,3,4", "--train-sections"),
    validation_sections: str = typer.Option("5", "--validation-sections"),
    test_sections: str = typer.Option("6", "--test-sections"),
    pretrain_epochs: int = typer.Option(8, "--pretrain-epochs", min=1),
    fine_tune_epochs: int = typer.Option(8, "--fine-tune-epochs", min=1),
    freeze_encoder_epochs: int = typer.Option(1, "--freeze-encoder-epochs", min=0),
    batch_size: int = typer.Option(24, "--batch-size", min=1),
    pretrain_lr: float = typer.Option(1e-3, "--pretrain-lr", min=1e-6),
    fine_tune_lr: float = typer.Option(8e-4, "--fine-tune-lr", min=1e-6),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", min=0.0),
    hidden_dim: int = typer.Option(64, "--hidden-dim", min=8),
    random_seed: int = typer.Option(42, "--random-seed"),
    force_pretrain: bool = typer.Option(False, "--force-pretrain/--reuse-pretrained"),
    models: str = typer.Option(
        "residual_sequence_cnn_gru,residual_sequence_cnn_gru_rain",
        "--models",
    ),
) -> None:
    base = np.load(base_dataset, allow_pickle=True)
    sequence = np.load(sequence_dataset, allow_pickle=True)
    x = base["x"].astype("float32")
    sequence_indices = sequence["sequence_indices"].astype("int64")
    rain = sequence["rain_features"].astype("float32")
    y = sequence["target"].astype("int64")
    sections = sequence["section"].astype("int64")

    train_ids = _parse_sections(train_sections)
    val_ids = _parse_sections(validation_sections)
    test_ids = _parse_sections(test_sections)
    train_idx = np.flatnonzero(np.isin(sections, sorted(train_ids)))
    val_idx = np.flatnonzero(np.isin(sections, sorted(val_ids)))
    test_idx = np.flatnonzero(np.isin(sections, sorted(test_ids)))
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Train/validation/test split produced an empty split.")
    if len(np.unique(y[train_idx])) < 2:
        raise ValueError("Training split must contain both target classes.")

    rain_mean = rain[train_idx].mean(axis=0, keepdims=True)
    rain_std = rain[train_idx].std(axis=0, keepdims=True)
    rain = (rain - rain_mean) / np.maximum(rain_std, 1e-6)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    history_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    pretrain_history: list[dict[str, object]] = []
    if pretrained_encoder.exists() and not force_pretrain:
        encoder_state = _load_encoder_state(pretrained_encoder)
        encoder_source = str(pretrained_encoder)
    else:
        brienz = np.load(brienz_dataset, allow_pickle=True)
        encoder_state, rows = _pretrain_encoder(
            brienz_x=brienz["x"].astype("float32"),
            family="residual",
            epochs=pretrain_epochs,
            batch_size=batch_size,
            lr=pretrain_lr,
            weight_decay=weight_decay,
            random_seed=random_seed,
        )
        pretrained_encoder = output_dir / "residual_sequence_brienz_autoencoder_encoder.pt"
        torch.save(
            {
                "encoder_state_dict": encoder_state,
                "family": "residual",
                "brienz_dataset": str(brienz_dataset),
                "pretrain_epochs": int(pretrain_epochs),
                "random_seed": int(random_seed),
            },
            pretrained_encoder,
        )
        encoder_source = str(pretrained_encoder)
        pretrain_history = [{"stage": "pretrain", **row} for row in rows]

    requested_models = _parse_models(models)
    device = detect_device()
    rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    history_rows: list[dict[str, object]] = []
    for item in pretrain_history:
        history_rows.append(item)

    for architecture in requested_models:
        use_rain = bool(MODEL_SPECS[architecture]["use_rain"])
        for initialization, state in [("scratch", None), ("brienz_autoencoder", encoder_state)]:
            result = _train_model(
                x=x,
                sequence_indices=sequence_indices,
                rain=rain,
                y=y,
                train_idx=train_idx,
                val_idx=val_idx,
                use_rain=use_rain,
                epochs=fine_tune_epochs,
                batch_size=batch_size,
                lr=fine_tune_lr,
                weight_decay=weight_decay,
                random_seed=random_seed,
                hidden_dim=hidden_dim,
                encoder_state=state,
                freeze_encoder_epochs=freeze_encoder_epochs if state is not None else 0,
            )
            model_id = f"{architecture}_{initialization}"
            checkpoint_path = output_dir / f"{model_id}.pt"
            torch.save(
                {
                    "state_dict": result.model.state_dict(),
                    "architecture": architecture,
                    "initialization": initialization,
                    "use_rain": use_rain,
                    "rain_mean": rain_mean,
                    "rain_std": rain_std,
                    "sequence_dataset": str(sequence_dataset),
                    "base_dataset": str(base_dataset),
                    "brienz_dataset": str(brienz_dataset) if initialization != "scratch" else "",
                    "pretrained_encoder": encoder_source if initialization != "scratch" else "",
                    "hidden_dim": int(hidden_dim),
                    "freeze_encoder_epochs": int(freeze_encoder_epochs if state is not None else 0),
                    "split": {
                        "train_sections": sorted(train_ids),
                        "validation_sections": sorted(val_ids),
                        "test_sections": sorted(test_ids),
                    },
                },
                checkpoint_path,
            )
            for item in result.history:
                history_rows.append(
                    {
                        "stage": "fine_tune",
                        "architecture": architecture,
                        "initialization": initialization,
                        "model": model_id,
                        **item,
                    }
                )

            for split_name, indices in [("validation", val_idx), ("test", test_idx)]:
                split_dataset = SequenceTensorDataset(
                    x,
                    sequence_indices,
                    rain,
                    y,
                    indices,
                    use_rain=use_rain,
                )
                prob = _predict(result.model.to(device), split_dataset, device, batch_size)
                metric = _metrics(y[indices], prob)
                rows.append(
                    {
                        "feature_set": "das_sequence_residual_rain" if use_rain else "das_sequence_residual",
                        "model": model_id,
                        "architecture": architecture,
                        "initialization": initialization,
                        "split": split_name,
                        "model_path": str(checkpoint_path),
                        "n_rows": int(len(indices)),
                        "positive_fraction": float(y[indices].mean()),
                        "sequence_length": int(sequence_indices.shape[1]),
                        "best_epoch": int(result.best_epoch),
                        "device": str(device),
                        **metric,
                    }
                )
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "section": sections[indices],
                            "window_start": sequence["window_start"][indices],
                            "window_end": sequence["window_end"][indices],
                            "phase": sequence["phase"][indices],
                            "target": y[indices],
                            "rain_6h_mm": sequence["rain_6h_mm"][indices],
                            "saa_relative_max_displacement_eastern": sequence[
                                "saa_relative_max_displacement_eastern"
                            ][indices],
                            "saa_relative_max_displacement_western": sequence[
                                "saa_relative_max_displacement_western"
                            ][indices],
                            "feature_set": "das_sequence_residual_rain" if use_rain else "das_sequence_residual",
                            "model": model_id,
                            "architecture": architecture,
                            "initialization": initialization,
                            "split": split_name,
                            "probability": prob,
                        }
                    )
                )

    metrics = pd.DataFrame(rows).sort_values(
        ["split", "architecture", "initialization"],
        ascending=[True, True, True],
    )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    history = pd.DataFrame(history_rows)
    metrics.to_csv(metrics_output, index=False)
    predictions.to_csv(predictions_output, index=False)
    history.to_csv(history_output, index=False)
    _plot_transfer(metrics, history[history["stage"] == "fine_tune"].copy(), figure_output)

    test = metrics[metrics["split"] == "test"].copy()
    comparisons = []
    for architecture in requested_models:
        model_test = test[test["architecture"] == architecture].set_index("initialization")
        if {"scratch", "brienz_autoencoder"}.issubset(model_test.index):
            comparisons.append(
                {
                    "architecture": architecture,
                    "delta_average_precision": float(
                        model_test.loc["brienz_autoencoder", "average_precision"]
                        - model_test.loc["scratch", "average_precision"]
                    ),
                    "delta_balanced_accuracy": float(
                        model_test.loc["brienz_autoencoder", "balanced_accuracy"]
                        - model_test.loc["scratch", "balanced_accuracy"]
                    ),
                    "delta_f1": float(
                        model_test.loc["brienz_autoencoder", "f1"] - model_test.loc["scratch", "f1"]
                    ),
                    "delta_brier": float(
                        model_test.loc["brienz_autoencoder", "brier"] - model_test.loc["scratch", "brier"]
                    ),
                }
            )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sequence_dataset": str(sequence_dataset),
        "base_dataset": str(base_dataset),
        "brienz_dataset": str(brienz_dataset),
        "pretrained_encoder": encoder_source,
        "models": requested_models,
        "fine_tune_epochs": int(fine_tune_epochs),
        "freeze_encoder_epochs": int(freeze_encoder_epochs),
        "batch_size": int(batch_size),
        "hidden_dim": int(hidden_dim),
        "random_seed": int(random_seed),
        "split": {
            "train_sections": sorted(train_ids),
            "validation_sections": sorted(val_ids),
            "test_sections": sorted(test_ids),
        },
        "n_sequences": int(len(sequence_indices)),
        "sequence_length": int(sequence_indices.shape[1]),
        "device": str(device),
        "test_metrics": test.to_dict(orient="records"),
        "transfer_deltas": comparisons,
        "claim_boundary": (
            "This tests cross-site Brienz self-supervised initialization for Hollin Hill temporal "
            "sequence models. It is a representation-transfer result, not a multi-event operational deployment."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote temporal transfer metrics: {metrics_output}")
    print(f"Wrote temporal transfer predictions: {predictions_output}")
    print(f"Wrote temporal transfer history: {history_output}")
    print(f"Wrote temporal transfer summary: {summary_output}")
    print(f"Wrote temporal transfer figure: {figure_output}")
    print(
        test[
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
        ].to_string(index=False)
    )
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    app()
