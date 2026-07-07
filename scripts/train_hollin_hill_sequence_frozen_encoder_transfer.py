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
from train_hollin_hill_dl import ResidualWaterfallCNN
from train_hollin_hill_sequence_model import _metrics, _parse_sections, _set_seed

app = typer.Typer()


MODEL_SPECS: dict[str, dict[str, bool]] = {
    "frozen_residual_gru": {"use_rain": False},
    "frozen_residual_gru_rain": {"use_rain": True},
}


class EmbeddingSequenceDataset(Dataset):
    def __init__(
        self,
        embeddings: np.ndarray,
        sequence_indices: np.ndarray,
        rain: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        use_rain: bool,
    ) -> None:
        self.embeddings = embeddings.astype("float32", copy=False)
        self.sequence_indices = sequence_indices.astype("int64")
        self.rain = rain.astype("float32", copy=False)
        self.y = y.astype("float32")
        self.indices = indices.astype("int64")
        self.use_rain = use_rain

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sequence_row = self.indices[idx]
        base_indices = self.sequence_indices[sequence_row]
        xb = torch.from_numpy(self.embeddings[base_indices])
        rb = torch.from_numpy(self.rain[sequence_row])
        if not self.use_rain:
            rb = torch.zeros_like(rb)
        yb = torch.tensor(self.y[sequence_row], dtype=torch.float32)
        return xb, rb, yb


class EmbeddingTemporalAttentionGRU(nn.Module):
    def __init__(self, embedding_dim: int = 64, rain_dim: int = 0, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.rain_dim = rain_dim
        self.temporal = nn.GRU(
            input_size=embedding_dim,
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
        temporal, _ = self.temporal(x)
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


def _parse_initializations(value: str) -> list[str]:
    requested = [part.strip() for part in value.split(",") if part.strip()]
    allowed = {"random", "brienz_autoencoder", "hollin_supervised"}
    unknown = sorted(set(requested) - allowed)
    if unknown:
        raise ValueError(f"Unknown initialization(s): {unknown}. Available: {sorted(allowed)}")
    if not requested:
        raise ValueError("At least one initialization is required.")
    return requested


def _load_brienz_encoder_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("encoder_state_dict") if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise ValueError(f"Could not read Brienz encoder_state_dict from {path}")
    return state


def _load_hollin_encoder_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Could not read Hollin model state_dict from {path}")
    state = {}
    for key, value in checkpoint["state_dict"].items():
        if key.startswith("encoder."):
            state[key.removeprefix("encoder.")] = value
    if not state:
        raise ValueError(f"No encoder weights found in {path}")
    return state


def _encoder_state_for_initialization(
    initialization: str,
    brienz_encoder: Path,
    hollin_supervised_checkpoint: Path,
) -> dict[str, torch.Tensor] | None:
    if initialization == "random":
        return None
    if initialization == "brienz_autoencoder":
        return _load_brienz_encoder_state(brienz_encoder)
    if initialization == "hollin_supervised":
        return _load_hollin_encoder_state(hollin_supervised_checkpoint)
    raise ValueError(f"Unsupported initialization: {initialization}")


def _encode_windows(
    x: np.ndarray,
    state: dict[str, torch.Tensor] | None,
    batch_size: int,
    random_seed: int,
) -> np.ndarray:
    _set_seed(random_seed)
    device = detect_device()
    encoder = ResidualWaterfallCNN(rain_dim=0).encoder.to(device)
    if state is not None:
        encoder.load_state_dict(state, strict=True)
    encoder.eval()
    rows: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size].astype("float32", copy=False)).unsqueeze(1)
            encoded = encoder(xb.to(device)).flatten(1)
            rows.append(encoded.cpu().numpy().astype("float32"))
    return np.concatenate(rows, axis=0)


def _predict(
    model: nn.Module,
    dataset: EmbeddingSequenceDataset,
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
    dataset: EmbeddingSequenceDataset,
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
    embeddings: np.ndarray,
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
) -> TrainResult:
    _set_seed(random_seed)
    device = detect_device()
    train_dataset = EmbeddingSequenceDataset(
        embeddings, sequence_indices, rain, y, train_idx, use_rain=use_rain
    )
    val_dataset = EmbeddingSequenceDataset(
        embeddings, sequence_indices, rain, y, val_idx, use_rain=use_rain
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    model = EmbeddingTemporalAttentionGRU(
        embedding_dim=embeddings.shape[1],
        rain_dim=rain.shape[1] if use_rain else 0,
        hidden_dim=hidden_dim,
    ).to(device)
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
            }
        )
        if score > best_score:
            best_score = score
            best_ap = ap
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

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
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation average precision")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Frozen Residual DAS Encoder Transfer to Hollin Temporal Warning")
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
    brienz_encoder: Path = typer.Option(
        Path("models/checkpoints/hollin_hill_brienz_transfer/residual_cnn_brienz_autoencoder_encoder.pt"),
        "--brienz-encoder",
    ),
    hollin_supervised_checkpoint: Path = typer.Option(
        Path("models/checkpoints/hollin_hill_dl/residual_cnn.pt"),
        "--hollin-supervised-checkpoint",
    ),
    output_dir: Path = typer.Option(
        Path("models/checkpoints/hollin_hill_sequence_frozen_encoder_transfer"),
        "--output-dir",
    ),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_metrics.csv"),
        "--metrics-output",
    ),
    predictions_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_predictions.csv"),
        "--predictions-output",
    ),
    history_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_history.csv"),
        "--history-output",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_sequence_frozen_encoder_transfer_summary.json"),
        "--summary-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/hollin_hill_sequence_frozen_encoder_transfer_summary.png"),
        "--figure-output",
    ),
    train_sections: str = typer.Option("1,2,3,4", "--train-sections"),
    validation_sections: str = typer.Option("5", "--validation-sections"),
    test_sections: str = typer.Option("6", "--test-sections"),
    epochs: int = typer.Option(20, "--epochs", min=1),
    batch_size: int = typer.Option(128, "--batch-size", min=1),
    encode_batch_size: int = typer.Option(256, "--encode-batch-size", min=1),
    lr: float = typer.Option(1e-3, "--lr", min=1e-6),
    weight_decay: float = typer.Option(1e-4, "--weight-decay", min=0.0),
    hidden_dim: int = typer.Option(64, "--hidden-dim", min=8),
    random_seed: int = typer.Option(42, "--random-seed"),
    models: str = typer.Option(
        "frozen_residual_gru,frozen_residual_gru_rain",
        "--models",
    ),
    initializations: str = typer.Option(
        "random,brienz_autoencoder,hollin_supervised",
        "--initializations",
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

    requested_models = _parse_models(models)
    requested_initializations = _parse_initializations(initializations)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    history_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    device = detect_device()
    rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    history_rows: list[dict[str, object]] = []
    embedding_manifest: list[dict[str, object]] = []

    for initialization in requested_initializations:
        encoder_state = _encoder_state_for_initialization(
            initialization,
            brienz_encoder=brienz_encoder,
            hollin_supervised_checkpoint=hollin_supervised_checkpoint,
        )
        embeddings = _encode_windows(
            x=x,
            state=encoder_state,
            batch_size=encode_batch_size,
            random_seed=random_seed,
        )
        embedding_path = output_dir / f"{initialization}_window_embeddings.npy"
        np.save(embedding_path, embeddings.astype("float32"))
        embedding_manifest.append(
            {
                "initialization": initialization,
                "embedding_path": str(embedding_path),
                "shape": list(embeddings.shape),
            }
        )

        for architecture in requested_models:
            use_rain = bool(MODEL_SPECS[architecture]["use_rain"])
            result = _train_model(
                embeddings=embeddings,
                sequence_indices=sequence_indices,
                rain=rain,
                y=y,
                train_idx=train_idx,
                val_idx=val_idx,
                use_rain=use_rain,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                random_seed=random_seed,
                hidden_dim=hidden_dim,
            )
            model_id = f"{architecture}_{initialization}"
            checkpoint_path = output_dir / f"{model_id}.pt"
            torch.save(
                {
                    "state_dict": result.model.state_dict(),
                    "architecture": architecture,
                    "initialization": initialization,
                    "use_rain": use_rain,
                    "embedding_path": str(embedding_path),
                    "rain_mean": rain_mean,
                    "rain_std": rain_std,
                    "sequence_dataset": str(sequence_dataset),
                    "base_dataset": str(base_dataset),
                    "hidden_dim": int(hidden_dim),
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
                        "architecture": architecture,
                        "initialization": initialization,
                        "model": model_id,
                        **item,
                    }
                )

            for split_name, indices in [("validation", val_idx), ("test", test_idx)]:
                split_dataset = EmbeddingSequenceDataset(
                    embeddings,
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
                        "feature_set": "frozen_residual_sequence_rain" if use_rain else "frozen_residual_sequence",
                        "model": model_id,
                        "architecture": architecture,
                        "initialization": initialization,
                        "split": split_name,
                        "model_path": str(checkpoint_path),
                        "embedding_path": str(embedding_path),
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
                            "feature_set": "frozen_residual_sequence_rain" if use_rain else "frozen_residual_sequence",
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
    _plot_transfer(metrics, history, figure_output)

    test = metrics[metrics["split"] == "test"].copy()
    comparisons = []
    for architecture in requested_models:
        model_test = test[test["architecture"] == architecture].set_index("initialization")
        if {"random", "brienz_autoencoder"}.issubset(model_test.index):
            comparisons.append(
                {
                    "architecture": architecture,
                    "reference": "random",
                    "candidate": "brienz_autoencoder",
                    "delta_average_precision": float(
                        model_test.loc["brienz_autoencoder", "average_precision"]
                        - model_test.loc["random", "average_precision"]
                    ),
                    "delta_balanced_accuracy": float(
                        model_test.loc["brienz_autoencoder", "balanced_accuracy"]
                        - model_test.loc["random", "balanced_accuracy"]
                    ),
                    "delta_f1": float(model_test.loc["brienz_autoencoder", "f1"] - model_test.loc["random", "f1"]),
                    "delta_brier": float(
                        model_test.loc["brienz_autoencoder", "brier"] - model_test.loc["random", "brier"]
                    ),
                }
            )
        if {"hollin_supervised", "brienz_autoencoder"}.issubset(model_test.index):
            comparisons.append(
                {
                    "architecture": architecture,
                    "reference": "hollin_supervised",
                    "candidate": "brienz_autoencoder",
                    "delta_average_precision": float(
                        model_test.loc["brienz_autoencoder", "average_precision"]
                        - model_test.loc["hollin_supervised", "average_precision"]
                    ),
                    "delta_balanced_accuracy": float(
                        model_test.loc["brienz_autoencoder", "balanced_accuracy"]
                        - model_test.loc["hollin_supervised", "balanced_accuracy"]
                    ),
                    "delta_f1": float(
                        model_test.loc["brienz_autoencoder", "f1"] - model_test.loc["hollin_supervised", "f1"]
                    ),
                    "delta_brier": float(
                        model_test.loc["brienz_autoencoder", "brier"] - model_test.loc["hollin_supervised", "brier"]
                    ),
                }
            )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sequence_dataset": str(sequence_dataset),
        "base_dataset": str(base_dataset),
        "brienz_encoder": str(brienz_encoder),
        "hollin_supervised_checkpoint": str(hollin_supervised_checkpoint),
        "models": requested_models,
        "initializations": requested_initializations,
        "embedding_manifest": embedding_manifest,
        "epochs": int(epochs),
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
        "comparisons": comparisons,
        "claim_boundary": (
            "This is a frozen encoder transfer ablation. Brienz autoencoder weights are not updated "
            "on Hollin tensors; only the temporal GRU/head is trained with Hollin labels."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote frozen transfer metrics: {metrics_output}")
    print(f"Wrote frozen transfer predictions: {predictions_output}")
    print(f"Wrote frozen transfer history: {history_output}")
    print(f"Wrote frozen transfer summary: {summary_output}")
    print(f"Wrote frozen transfer figure: {figure_output}")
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
