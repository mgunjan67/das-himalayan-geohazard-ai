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
from torch.utils.data import DataLoader, Dataset

from das_geohazard.models_dl import detect_device
from train_hollin_hill_dl import (
    CompactWaterfallCNN,
    HollinTensorDataset,
    ResidualWaterfallCNN,
    _metrics,
    _parse_sections,
    _predict,
)

app = typer.Typer()


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TensorOnlyDataset(Dataset):
    def __init__(self, x: np.ndarray) -> None:
        self.x = x.astype("float32", copy=False)

    def __len__(self) -> int:
        return int(len(self.x))

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.x[idx]).unsqueeze(0)


class EncoderAutoencoder(nn.Module):
    def __init__(self, family: str) -> None:
        super().__init__()
        if family == "compact":
            self.encoder = CompactWaterfallCNN(rain_dim=0).encoder
        elif family == "residual":
            self.encoder = ResidualWaterfallCNN(rain_dim=0).encoder
        else:
            raise ValueError(f"Unsupported encoder family: {family}")
        self.decoder = nn.Sequential(
            nn.Linear(64, 64 * 6 * 6),
            nn.GELU(),
            nn.Unflatten(1, (64, 6, 6)),
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x).flatten(1)
        return self.decoder(encoded)


def _make_classifier(model_name: str) -> nn.Module:
    if model_name == "compact_cnn":
        return CompactWaterfallCNN(rain_dim=0)
    if model_name == "residual_cnn":
        return ResidualWaterfallCNN(rain_dim=0)
    raise ValueError("Only DAS-only compact_cnn and residual_cnn are supported for Brienz transfer.")


def _family(model_name: str) -> str:
    if model_name == "compact_cnn":
        return "compact"
    if model_name == "residual_cnn":
        return "residual"
    raise ValueError(f"Unsupported model: {model_name}")


@dataclass
class FinetuneResult:
    model: nn.Module
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_average_precision: float


def _pretrain_encoder(
    brienz_x: np.ndarray,
    family: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    random_seed: int,
) -> tuple[dict[str, torch.Tensor], list[dict[str, float]]]:
    _set_seed(random_seed)
    device = detect_device()
    dataset = TensorOnlyDataset(brienz_x)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = EncoderAutoencoder(family=family).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    history: list[dict[str, float]] = []
    best_state = deepcopy(model.encoder.state_dict())
    best_loss = np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for xb in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total += len(xb)
        epoch_loss = total_loss / max(total, 1)
        history.append({"epoch": epoch, "pretrain_loss": epoch_loss})
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = deepcopy(model.encoder.state_dict())
    return best_state, history


def _evaluate_loss(
    model: nn.Module,
    dataset: HollinTensorDataset,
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
            yb = yb.to(device)
            loss = criterion(model(xb, None), yb)
            total_loss += float(loss.item()) * len(xb)
            total += len(xb)
    return total_loss / max(total, 1)


def _fine_tune(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    model_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    random_seed: int,
    encoder_state: dict[str, torch.Tensor] | None,
) -> FinetuneResult:
    _set_seed(random_seed)
    device = detect_device()
    model = _make_classifier(model_name).to(device)
    if encoder_state is not None:
        model.encoder.load_state_dict(encoder_state, strict=True)
    rain = np.zeros((len(x), 1), dtype=np.float32)
    train_dataset = HollinTensorDataset(x, rain, y, train_idx, use_rain=False)
    val_dataset = HollinTensorDataset(x, rain, y, val_idx, use_rain=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    y_train = y[train_idx]
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = deepcopy(model.state_dict())
    best_ap = -np.inf
    best_epoch = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for xb, _, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb, None), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total += len(xb)
        train_loss = total_loss / max(total, 1)
        val_loss = _evaluate_loss(model, val_dataset, criterion, device, batch_size)
        val_prob = _predict(model, val_dataset, device, batch_size)
        val_metrics = _metrics(y[val_idx], val_prob)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_average_precision": val_metrics["average_precision"],
            "validation_roc_auc": val_metrics["roc_auc"],
            "validation_f1": val_metrics["f1"],
            "validation_brier": val_metrics["brier"],
        }
        history.append(row)
        if val_metrics["average_precision"] > best_ap:
            best_ap = val_metrics["average_precision"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return FinetuneResult(model, history, best_epoch, float(best_ap))


def _plot_transfer(metrics: pd.DataFrame, history: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    test = metrics[metrics["split"] == "test"].copy()
    labels = [f"{row.model}\n{row.initialization}" for row in test.itertuples()]
    axes[0].bar(np.arange(len(test)), test["average_precision"], color="#2f6f6d")
    axes[0].set_xticks(np.arange(len(test)), labels, rotation=30, ha="right")
    axes[0].set_ylabel("test average precision")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, axis="y", alpha=0.25)
    for key, group in history[history["stage"] == "fine_tune"].groupby(["model", "initialization"]):
        axes[1].plot(group["epoch"], group["validation_average_precision"], marker="o", label=f"{key[0]} {key[1]}")
    axes[1].set_xlabel("fine-tuning epoch")
    axes[1].set_ylabel("validation average precision")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Brienz-to-Hollin DAS Encoder Transfer")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _parse_models(value: str) -> list[str]:
    models = [part.strip() for part in value.split(",") if part.strip()]
    allowed = {"compact_cnn", "residual_cnn"}
    unknown = sorted(set(models) - allowed)
    if unknown:
        raise ValueError(f"Unsupported model(s): {unknown}. Allowed: {sorted(allowed)}")
    if not models:
        raise ValueError("At least one model is required.")
    return models


@app.command()
def main(
    hollin_dataset: Path = typer.Option(
        Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"),
        "--hollin-dataset",
    ),
    brienz_dataset: Path = typer.Option(
        Path("data/processed/brienz_envidat/raw_waterfall_tensors_300s.npz"),
        "--brienz-dataset",
    ),
    output_dir: Path = typer.Option(
        Path("models/checkpoints/hollin_hill_brienz_transfer"),
        "--output-dir",
    ),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_brienz_transfer_metrics.csv"),
        "--metrics-output",
    ),
    predictions_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_brienz_transfer_predictions.csv"),
        "--predictions-output",
    ),
    history_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_brienz_transfer_history.csv"),
        "--history-output",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_brienz_transfer_summary.json"),
        "--summary-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_brienz_transfer_summary.png"),
        "--figure-output",
    ),
    train_sections: str = typer.Option("1,2,3,4", "--train-sections"),
    validation_sections: str = typer.Option("5", "--validation-sections"),
    test_sections: str = typer.Option("6", "--test-sections"),
    pretrain_epochs: int = typer.Option(8, "--pretrain-epochs", min=1),
    fine_tune_epochs: int = typer.Option(8, "--fine-tune-epochs", min=1),
    batch_size: int = typer.Option(64, "--batch-size", min=1),
    pretrain_lr: float = typer.Option(1e-3, "--pretrain-lr", min=1e-6),
    fine_tune_lr: float = typer.Option(1e-3, "--fine-tune-lr", min=1e-6),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", min=0.0),
    random_seed: int = typer.Option(42, "--random-seed"),
    models: str = typer.Option("compact_cnn,residual_cnn", "--models"),
) -> None:
    hollin = np.load(hollin_dataset, allow_pickle=True)
    brienz = np.load(brienz_dataset, allow_pickle=True)
    x = hollin["x"].astype("float32")
    y = hollin["target"].astype("int64")
    sections = hollin["section"].astype("int64")
    brienz_x = brienz["x"].astype("float32")

    train_ids = _parse_sections(train_sections)
    val_ids = _parse_sections(validation_sections)
    test_ids = _parse_sections(test_sections)
    train_idx = np.flatnonzero(np.isin(sections, sorted(train_ids)))
    val_idx = np.flatnonzero(np.isin(sections, sorted(val_ids)))
    test_idx = np.flatnonzero(np.isin(sections, sorted(test_ids)))
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Train/validation/test split produced an empty split.")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    history_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    requested_models = _parse_models(models)
    device = str(detect_device())
    rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    history_rows: list[dict[str, object]] = []
    rain_dummy = np.zeros((len(x), 1), dtype=np.float32)

    for model_name in requested_models:
        family = _family(model_name)
        encoder_state, pretrain_history = _pretrain_encoder(
            brienz_x=brienz_x,
            family=family,
            epochs=pretrain_epochs,
            batch_size=batch_size,
            lr=pretrain_lr,
            weight_decay=weight_decay,
            random_seed=random_seed,
        )
        pretrain_encoder_path = output_dir / f"{model_name}_brienz_autoencoder_encoder.pt"
        torch.save(
            {
                "encoder_state_dict": encoder_state,
                "model": model_name,
                "family": family,
                "brienz_dataset": str(brienz_dataset),
                "pretrain_epochs": pretrain_epochs,
            },
            pretrain_encoder_path,
        )
        for row in pretrain_history:
            history_rows.append(
                {
                    "stage": "pretrain",
                    "model": model_name,
                    "initialization": "brienz_autoencoder",
                    **row,
                }
            )

        for initialization, state in [("scratch", None), ("brienz_autoencoder", encoder_state)]:
            result = _fine_tune(
                x=x,
                y=y,
                train_idx=train_idx,
                val_idx=val_idx,
                model_name=model_name,
                epochs=fine_tune_epochs,
                batch_size=batch_size,
                lr=fine_tune_lr,
                weight_decay=weight_decay,
                random_seed=random_seed,
                encoder_state=state,
            )
            checkpoint_path = output_dir / f"{model_name}_{initialization}.pt"
            torch.save(
                {
                    "state_dict": result.model.state_dict(),
                    "model": model_name,
                    "initialization": initialization,
                    "hollin_dataset": str(hollin_dataset),
                    "brienz_dataset": str(brienz_dataset) if initialization != "scratch" else "",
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
                        "model": model_name,
                        "initialization": initialization,
                        **item,
                    }
                )
            for split_name, indices in [("validation", val_idx), ("test", test_idx)]:
                dataset = HollinTensorDataset(x, rain_dummy, y, indices, use_rain=False)
                prob = _predict(result.model.to(detect_device()), dataset, detect_device(), batch_size)
                metric = _metrics(y[indices], prob)
                rows.append(
                    {
                        "model": model_name,
                        "initialization": initialization,
                        "split": split_name,
                        "model_path": str(checkpoint_path),
                        "n_rows": int(len(indices)),
                        "positive_fraction": float(y[indices].mean()),
                        "best_epoch": int(result.best_epoch),
                        "device": device,
                        **metric,
                    }
                )
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "section": sections[indices],
                            "window_start": hollin["window_start"][indices],
                            "window_end": hollin["window_end"][indices],
                            "phase": hollin["phase"][indices],
                            "target": y[indices],
                            "model": model_name,
                            "initialization": initialization,
                            "split": split_name,
                            "probability": prob,
                        }
                    )
                )

    metrics = pd.DataFrame(rows).sort_values(
        ["split", "model", "initialization"],
        ascending=[True, True, True],
    )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    history = pd.DataFrame(history_rows)
    metrics.to_csv(metrics_output, index=False)
    predictions.to_csv(predictions_output, index=False)
    history.to_csv(history_output, index=False)
    _plot_transfer(metrics, history, figure_output)

    test = metrics[metrics["split"] == "test"].copy()
    comparisons = []
    for model_name in requested_models:
        model_test = test[test["model"] == model_name].set_index("initialization")
        if {"scratch", "brienz_autoencoder"}.issubset(model_test.index):
            comparisons.append(
                {
                    "model": model_name,
                    "delta_average_precision": float(
                        model_test.loc["brienz_autoencoder", "average_precision"]
                        - model_test.loc["scratch", "average_precision"]
                    ),
                    "delta_balanced_accuracy": float(
                        model_test.loc["brienz_autoencoder", "balanced_accuracy"]
                        - model_test.loc["scratch", "balanced_accuracy"]
                    ),
                    "delta_f1": float(model_test.loc["brienz_autoencoder", "f1"] - model_test.loc["scratch", "f1"]),
                }
            )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hollin_dataset": str(hollin_dataset),
        "brienz_dataset": str(brienz_dataset),
        "models": requested_models,
        "pretrain_epochs": int(pretrain_epochs),
        "fine_tune_epochs": int(fine_tune_epochs),
        "split": {
            "train_sections": sorted(train_ids),
            "validation_sections": sorted(val_ids),
            "test_sections": sorted(test_ids),
        },
        "n_brienz_pretrain_tensors": int(len(brienz_x)),
        "n_hollin_windows": int(len(x)),
        "device": device,
        "test_metrics": test.to_dict(orient="records"),
        "transfer_deltas": comparisons,
        "claim_boundary": (
            "This is a Brienz-to-Hollin DAS-only encoder initialization test. "
            "It tests representation transfer, not external validation of Hollin warning lead time."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote transfer metrics: {metrics_output}")
    print(f"Wrote transfer predictions: {predictions_output}")
    print(f"Wrote transfer history: {history_output}")
    print(f"Wrote transfer summary: {summary_output}")
    print(f"Wrote transfer figure: {figure_output}")
    print(test[["model", "initialization", "balanced_accuracy", "f1", "roc_auc", "average_precision", "brier"]].to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    app()
