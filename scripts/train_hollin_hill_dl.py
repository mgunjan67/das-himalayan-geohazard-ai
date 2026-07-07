from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
import typer

from das_geohazard.models_dl import detect_device

app = typer.Typer()


def _parse_sections(value: str) -> set[int]:
    sections = {int(part.strip()) for part in value.split(",") if part.strip()}
    if not sections:
        raise ValueError("At least one section is required.")
    return sections


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HollinTensorDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        rain: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        use_rain: bool,
    ) -> None:
        self.x = x
        self.rain = rain
        self.y = y.astype("float32")
        self.indices = indices.astype("int64")
        self.use_rain = use_rain

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        real_idx = self.indices[idx]
        xb = torch.from_numpy(self.x[real_idx].astype("float32", copy=False)).unsqueeze(0)
        rb = torch.from_numpy(self.rain[real_idx].astype("float32", copy=False))
        if not self.use_rain:
            rb = torch.zeros_like(rb)
        yb = torch.tensor(self.y[real_idx], dtype=torch.float32)
        return xb, rb, yb


class CompactWaterfallCNN(nn.Module):
    def __init__(self, rain_dim: int = 0, dropout: float = 0.25) -> None:
        super().__init__()
        self.rain_dim = rain_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        if rain_dim:
            self.rain_encoder = nn.Sequential(
                nn.Linear(rain_dim, 16),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_in = 80
        else:
            self.rain_encoder = None
            head_in = 64
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, rain: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.encoder(x).flatten(1)
        if self.rain_encoder is not None:
            if rain is None:
                raise ValueError("rain features are required for this model")
            encoded = torch.cat([encoded, self.rain_encoder(rain)], dim=1)
        return self.head(encoded).squeeze(1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if in_channels != out_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.net(x) + self.skip(x))


class ResidualWaterfallCNN(nn.Module):
    def __init__(self, rain_dim: int = 0, dropout: float = 0.30) -> None:
        super().__init__()
        self.rain_dim = rain_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            ResidualBlock(16, 16),
            ResidualBlock(16, 32, stride=2),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        if rain_dim:
            self.rain_encoder = nn.Sequential(
                nn.Linear(rain_dim, 16),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_in = 80
        else:
            self.rain_encoder = None
            head_in = 64
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, rain: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.encoder(x).flatten(1)
        if self.rain_encoder is not None:
            if rain is None:
                raise ValueError("rain features are required for this model")
            encoded = torch.cat([encoded, self.rain_encoder(rain)], dim=1)
        return self.head(encoded).squeeze(1)


MODEL_SPECS: dict[str, dict[str, object]] = {
    "compact_cnn": {"use_rain": False, "family": "compact"},
    "hybrid_cnn_rain": {"use_rain": True, "family": "compact"},
    "residual_cnn": {"use_rain": False, "family": "residual"},
    "hybrid_residual_cnn_rain": {"use_rain": True, "family": "residual"},
}


def _parse_models(value: str) -> list[str]:
    requested = [part.strip() for part in value.split(",") if part.strip()]
    if not requested:
        raise ValueError("At least one model is required.")
    unknown = sorted(set(requested) - set(MODEL_SPECS))
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Available: {sorted(MODEL_SPECS)}")
    return requested


def _make_model(model_name: str, rain_dim: int) -> nn.Module:
    family = str(MODEL_SPECS[model_name]["family"])
    if family == "compact":
        return CompactWaterfallCNN(rain_dim=rain_dim)
    if family == "residual":
        return ResidualWaterfallCNN(rain_dim=rain_dim)
    raise ValueError(f"Unsupported model family: {family}")


@dataclass
class TrainResult:
    model: nn.Module
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_average_precision: float


def _metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, prob)),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["average_precision"] = float(average_precision_score(y_true, prob))
    else:
        out["roc_auc"] = np.nan
        out["average_precision"] = np.nan
    return out


def _predict(
    model: nn.Module,
    dataset: HollinTensorDataset,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs = []
    model.eval()
    with torch.no_grad():
        for xb, rb, _ in loader:
            logits = model(xb.to(device), rb.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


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
            rb = rb.to(device)
            yb = yb.to(device)
            loss = criterion(model(xb, rb), yb)
            total_loss += float(loss.item()) * len(xb)
            total += len(xb)
    return total_loss / max(total, 1)


def _train_model(
    x: np.ndarray,
    rain: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    model_name: str,
    use_rain: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    random_seed: int,
) -> TrainResult:
    _set_seed(random_seed)
    device = detect_device()
    train_dataset = HollinTensorDataset(x, rain, y, train_idx, use_rain=use_rain)
    val_dataset = HollinTensorDataset(x, rain, y, val_idx, use_rain=use_rain)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    model = _make_model(model_name, rain_dim=rain.shape[1] if use_rain else 0).to(device)
    y_train = y[train_idx]
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = deepcopy(model.state_dict())
    best_ap = -np.inf
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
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
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_average_precision": val_metrics["average_precision"],
            "validation_roc_auc": val_metrics["roc_auc"],
            "validation_f1": val_metrics["f1"],
            "validation_brier": val_metrics["brier"],
        }
        history.append(record)
        if val_metrics["average_precision"] > best_ap:
            best_ap = val_metrics["average_precision"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return TrainResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_average_precision=float(best_ap),
    )


def _plot_history(history_rows: list[dict[str, object]], output: Path) -> None:
    history = pd.DataFrame(history_rows)
    if history.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model_name, group in history.groupby("model"):
        axes[0].plot(group["epoch"], group["train_loss"], marker="o", label=f"{model_name} train")
        axes[0].plot(group["epoch"], group["validation_loss"], marker="s", label=f"{model_name} val")
        axes[1].plot(group["epoch"], group["validation_average_precision"], marker="o", label=model_name)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation average precision")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Hollin Hill DL Training Curves")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


@app.command()
def main(
    dataset: Path = typer.Option(Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"), "--dataset"),
    output_dir: Path = typer.Option(Path("models/checkpoints/hollin_hill_dl"), "--output-dir"),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_metrics.csv"),
        "--metrics-output",
    ),
    predictions_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_predictions.csv"),
        "--predictions-output",
    ),
    history_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_training_history.csv"),
        "--history-output",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_training_summary.json"),
        "--summary-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_dl_training_curves.png"),
        "--figure-output",
    ),
    train_sections: str = typer.Option("1,2,3,4", "--train-sections"),
    validation_sections: str = typer.Option("5", "--validation-sections"),
    test_sections: str = typer.Option("6", "--test-sections"),
    epochs: int = typer.Option(10, "--epochs", min=1),
    batch_size: int = typer.Option(64, "--batch-size", min=1),
    lr: float = typer.Option(1e-3, "--lr", min=1e-6),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", min=0.0),
    random_seed: int = typer.Option(42, "--random-seed"),
    models: str = typer.Option(
        "compact_cnn,hybrid_cnn_rain",
        "--models",
        help="Comma-separated model names. Available: compact_cnn, hybrid_cnn_rain, residual_cnn, hybrid_residual_cnn_rain.",
    ),
) -> None:
    payload = np.load(dataset, allow_pickle=True)
    x = payload["x"].astype("float32")
    rain = payload["rain_features"].astype("float32")
    y = payload["target"].astype("int64")
    sections = payload["section"].astype("int64")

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

    requested_models = _parse_models(models)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    history_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    prediction_frames = []
    history_rows: list[dict[str, object]] = []
    device = str(detect_device())
    for model_name in requested_models:
        use_rain = bool(MODEL_SPECS[model_name]["use_rain"])
        result = _train_model(
            x=x,
            rain=rain,
            y=y,
            train_idx=train_idx,
            val_idx=val_idx,
            model_name=model_name,
            use_rain=use_rain,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            random_seed=random_seed,
        )
        checkpoint_path = output_dir / f"{model_name}.pt"
        torch.save(
            {
                "state_dict": result.model.state_dict(),
                "model": model_name,
                "use_rain": use_rain,
                "rain_mean": rain_mean,
                "rain_std": rain_std,
                "dataset": str(dataset),
                "split": {
                    "train_sections": sorted(train_ids),
                    "validation_sections": sorted(val_ids),
                    "test_sections": sorted(test_ids),
                },
            },
            checkpoint_path,
        )
        for item in result.history:
            history_rows.append({"model": model_name, **item})

        for split_name, indices in [("validation", val_idx), ("test", test_idx)]:
            split_dataset = HollinTensorDataset(x, rain, y, indices, use_rain=use_rain)
            prob = _predict(result.model.to(detect_device()), split_dataset, detect_device(), batch_size)
            metrics = _metrics(y[indices], prob)
            rows.append(
                {
                    "feature_set": "das_tensor_rain" if use_rain else "das_tensor",
                    "model": model_name,
                    "split": split_name,
                    "model_path": str(checkpoint_path),
                    "n_rows": int(len(indices)),
                    "positive_fraction": float(y[indices].mean()),
                    "best_epoch": result.best_epoch,
                    "device": device,
                    **metrics,
                }
            )
            pred_frame = pd.DataFrame(
                {
                    "section": sections[indices],
                    "window_start": payload["window_start"][indices],
                    "window_end": payload["window_end"][indices],
                    "phase": payload["phase"][indices],
                    "target": y[indices],
                    "rain_6h_mm": payload["rain_6h_mm"][indices],
                    "saa_relative_max_displacement_eastern": payload[
                        "saa_relative_max_displacement_eastern"
                    ][indices],
                    "saa_relative_max_displacement_western": payload[
                        "saa_relative_max_displacement_western"
                    ][indices],
                    "feature_set": "das_tensor_rain" if use_rain else "das_tensor",
                    "model": model_name,
                    "split": split_name,
                    "probability": prob,
                }
            )
            prediction_frames.append(pred_frame)

    metrics_df = pd.DataFrame(rows).sort_values(
        ["split", "average_precision", "f1"], ascending=[True, False, False]
    )
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    history_df = pd.DataFrame(history_rows)
    metrics_df.to_csv(metrics_output, index=False)
    predictions_df.to_csv(predictions_output, index=False)
    history_df.to_csv(history_output, index=False)
    _plot_history(history_rows, figure_output)

    best = metrics_df[metrics_df["split"] == "validation"].iloc[0]
    summary = {
        "dataset": str(dataset),
        "models": requested_models,
        "available_models": sorted(MODEL_SPECS),
        "best_validation_model": best.to_dict(),
        "split": {
            "train_sections": sorted(train_ids),
            "validation_sections": sorted(val_ids),
            "test_sections": sorted(test_ids),
        },
        "epochs": epochs,
        "batch_size": batch_size,
        "device": device,
        "caveat": (
            "Real-data section-held-out DL benchmark. This is stronger than synthetic testing, "
            "but still not independent event/site validation."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote DL metrics: {metrics_output}")
    print(f"Wrote DL predictions: {predictions_output}")
    print(f"Wrote DL history: {history_output}")
    print(f"Wrote DL summary: {summary_output}")
    print(f"Wrote DL figure: {figure_output}")
    print(
        metrics_df[metrics_df["split"] == "test"][
            ["feature_set", "model", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    app()
