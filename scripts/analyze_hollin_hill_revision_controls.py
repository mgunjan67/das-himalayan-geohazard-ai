from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import typer
import yaml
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

from das_geohazard.models_dl import detect_device

app = typer.Typer()


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for event in config["critical_events"].values():
        event["time"] = pd.Timestamp(event["time"])
    for phase in config["phase_definitions"]:
        phase["start"] = pd.Timestamp(phase["start"])
        phase["end"] = pd.Timestamp(phase["end"])
    return config


class RainSequenceDataset(Dataset):
    def __init__(self, rain_sequence: np.ndarray, rain_final: np.ndarray, y: np.ndarray, indices: np.ndarray) -> None:
        self.rain_sequence = rain_sequence.astype("float32")
        self.rain_final = rain_final.astype("float32")
        self.y = y.astype("float32")
        self.indices = indices.astype("int64")

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.indices[idx]
        return (
            torch.from_numpy(self.rain_sequence[row]),
            torch.from_numpy(self.rain_final[row]),
            torch.tensor(self.y[row], dtype=torch.float32),
        )


class RainMLP(nn.Module):
    def __init__(self, rain_dim: int, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(rain_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, rain_sequence: torch.Tensor, rain_final: torch.Tensor) -> torch.Tensor:
        del rain_sequence
        return self.net(rain_final).squeeze(1)


class RainGRU(nn.Module):
    def __init__(self, rain_dim: int, hidden_dim: int = 56, dropout: float = 0.2) -> None:
        super().__init__()
        self.temporal = nn.GRU(rain_dim, hidden_dim, num_layers=1, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(hidden_dim, 24), nn.GELU(), nn.Linear(24, 1))
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, rain_sequence: torch.Tensor, rain_final: torch.Tensor) -> torch.Tensor:
        del rain_final
        temporal, _ = self.temporal(rain_sequence)
        weights = torch.softmax(self.attention(temporal), dim=1)
        pooled = torch.sum(weights * temporal, dim=1)
        return self.head(pooled).squeeze(1)


@dataclass
class TrainResult:
    model: nn.Module
    history: list[dict[str, float]]
    best_epoch: int


def _predict(model: nn.Module, dataset: RainSequenceDataset, device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    out: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for rain_seq, rain_final, _ in loader:
            logits = model(rain_seq.to(device), rain_final.to(device))
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


def _evaluate_loss(
    model: nn.Module,
    dataset: RainSequenceDataset,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
) -> float:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total = 0
    total_loss = 0.0
    model.eval()
    with torch.no_grad():
        for rain_seq, rain_final, yb in loader:
            rain_seq = rain_seq.to(device)
            rain_final = rain_final.to(device)
            yb = yb.to(device)
            loss = criterion(model(rain_seq, rain_final), yb)
            total += len(yb)
            total_loss += float(loss.item()) * len(yb)
    return total_loss / max(total, 1)


def _train_model(
    model: nn.Module,
    rain_sequence: np.ndarray,
    rain_final: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> TrainResult:
    _set_seed(seed)
    device = detect_device()
    model = model.to(device)
    train_ds = RainSequenceDataset(rain_sequence, rain_final, y, train_idx)
    val_ds = RainSequenceDataset(rain_sequence, rain_final, y, val_idx)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    y_train = y[train_idx]
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = deepcopy(model.state_dict())
    best_score = -np.inf
    best_epoch = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        total_loss = 0.0
        for rain_seq, rain_final, yb in train_loader:
            rain_seq = rain_seq.to(device)
            rain_final = rain_final.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(rain_seq, rain_final), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += len(yb)
            total_loss += float(loss.item()) * len(yb)
        val_prob = _predict(model, val_ds, device, batch_size)
        val_metrics = _metrics(y[val_idx], val_prob)
        val_loss = _evaluate_loss(model, val_ds, criterion, device, batch_size)
        score = val_metrics["average_precision"] if np.isfinite(val_metrics["average_precision"]) else val_metrics["f1"]
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total_loss / max(total, 1),
                "validation_loss": val_loss,
                "validation_average_precision": val_metrics["average_precision"],
                "validation_roc_auc": val_metrics["roc_auc"],
                "validation_f1": val_metrics["f1"],
                "validation_brier": val_metrics["brier"],
            }
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return TrainResult(model=model, history=history, best_epoch=best_epoch)


def _timeline_from_predictions(df: pd.DataFrame, split: str) -> pd.DataFrame:
    data = df[df["split"] == split].copy()
    data["window_end"] = pd.to_datetime(data["window_end"])
    return (
        data.groupby("window_end", as_index=False)
        .agg(
            probability=("probability", "mean"),
            phase=("phase", "first"),
            target=("target", "max"),
            rain_6h_mm=("rain_6h_mm", "max"),
        )
        .sort_values("window_end")
    )


def _alerts(
    timeline: pd.DataFrame,
    watch_threshold: float,
    high_threshold: float,
    min_rain_6h_mm: float,
    persistence_windows: int,
    cooldown_minutes: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    timeline = timeline.copy()
    rain_gate = timeline["rain_6h_mm"].fillna(0.0) >= min_rain_6h_mm
    timeline["state"] = "normal"
    timeline.loc[(timeline["probability"] >= watch_threshold) & rain_gate, "state"] = "watch"
    timeline.loc[(timeline["probability"] >= high_threshold) & rain_gate, "state"] = "high"
    rows = []
    recent: list[str] = []
    last_alert_time: pd.Timestamp | None = None
    cooldown = timedelta(minutes=float(cooldown_minutes))
    for row in timeline.itertuples(index=False):
        recent.append(row.state)
        recent = recent[-persistence_windows:]
        if len(recent) < persistence_windows:
            continue
        if last_alert_time is not None and row.window_end - last_alert_time < cooldown:
            continue
        if all(state == "high" for state in recent):
            severity = "HIGH"
        elif all(state in {"watch", "high"} for state in recent):
            severity = "WATCH"
        else:
            continue
        rows.append(
            {
                "timestamp": row.window_end,
                "severity": severity,
                "probability": float(row.probability),
                "rain_6h_mm": float(row.rain_6h_mm),
                "phase": row.phase,
            }
        )
        last_alert_time = row.window_end
    return timeline, pd.DataFrame(rows)


def _first(alerts: pd.DataFrame, severities: set[str], before: pd.Timestamp | None = None) -> pd.Timestamp | None:
    if alerts.empty:
        return None
    subset = alerts[alerts["severity"].isin(severities)]
    if before is not None:
        subset = subset[subset["timestamp"] <= before]
    if subset.empty:
        return None
    return pd.Timestamp(subset["timestamp"].iloc[0])


def _lead(event_time: pd.Timestamp, alert_time: pd.Timestamp | None) -> float | None:
    if alert_time is None:
        return None
    return float((event_time - alert_time).total_seconds() / 3600.0)


def _replay_metrics(
    predictions: pd.DataFrame,
    split: str,
    watch_threshold: float,
    high_threshold: float,
    min_rain_6h_mm: float,
    events: dict[str, Any],
    post_peak_start: pd.Timestamp,
    sample_step_seconds: float,
    persistence_windows: int = 2,
    cooldown_minutes: float = 90.0,
) -> dict[str, Any]:
    rainfall_start = events["rainfall_start"]["time"]
    head = events["approximate_head_scarp_onset"]["time"]
    rupture = events["rupture_zone_triggering"]["time"]
    peak = events["peak_rupture_zone_strain_rate"]["time"]
    timeline = _timeline_from_predictions(predictions, split=split)
    timeline, alerts = _alerts(
        timeline,
        watch_threshold=watch_threshold,
        high_threshold=high_threshold,
        min_rain_6h_mm=min_rain_6h_mm,
        persistence_windows=persistence_windows,
        cooldown_minutes=cooldown_minutes,
    )
    high = timeline["state"] == "high"
    high_hours = float(high.sum() * sample_step_seconds / 3600.0)
    positive_high_hours = float((high & (timeline["target"] == 1)).sum() * sample_step_seconds / 3600.0)
    high_precision = positive_high_hours / high_hours if high_hours > 0 else np.nan
    first_watch = _first(alerts, {"WATCH", "HIGH"})
    first_high = _first(alerts, {"HIGH"})
    first_watch_before_head = _first(alerts, {"WATCH", "HIGH"}, before=head)
    first_high_before_rupture = _first(alerts, {"HIGH"}, before=rupture)
    return {
        "split": split,
        "watch_threshold": watch_threshold,
        "high_threshold": high_threshold,
        "min_rain_6h_mm": min_rain_6h_mm,
        "n_alerts": int(len(alerts)),
        "false_alerts_before_rainfall": int((alerts["timestamp"] < rainfall_start).sum()) if not alerts.empty else 0,
        "first_watch_or_high": None if first_watch is None else first_watch.isoformat(),
        "first_high": None if first_high is None else first_high.isoformat(),
        "lead_hours_first_watch_to_head_scarp_onset": _lead(head, first_watch_before_head),
        "lead_hours_first_high_to_rupture": _lead(rupture, first_high_before_rupture),
        "lead_hours_first_high_to_peak": _lead(peak, first_high),
        "time_in_watch_or_high_hours": float(timeline["state"].isin(["watch", "high"]).sum() * sample_step_seconds / 3600.0),
        "time_in_high_alert_hours": high_hours,
        "high_alert_hours_after_rain_before_head": float(
            (high & (timeline["window_end"] >= rainfall_start) & (timeline["window_end"] < head)).sum()
            * sample_step_seconds
            / 3600.0
        ),
        "high_alert_hours_after_rain_before_rupture": float(
            (high & (timeline["window_end"] >= rainfall_start) & (timeline["window_end"] < rupture)).sum()
            * sample_step_seconds
            / 3600.0
        ),
        "post_peak_high_alert_hours": float(
            (high & (timeline["window_end"] >= post_peak_start)).sum() * sample_step_seconds / 3600.0
        ),
        "high_alert_time_precision": high_precision,
    }


def _select_operating_point(grid: pd.DataFrame) -> pd.Series:
    candidates = grid.copy()
    candidates["lead_for_sort"] = candidates["lead_hours_first_high_to_rupture"].fillna(-1e9)
    candidates["valid_lead"] = candidates["lead_hours_first_high_to_rupture"].notna()
    candidates = candidates.sort_values(
        [
            "false_alerts_before_rainfall",
            "valid_lead",
            "lead_for_sort",
            "time_in_high_alert_hours",
            "n_alerts",
        ],
        ascending=[True, False, False, True, True],
    )
    return candidates.iloc[0]


def _unique_timestamp_metrics(predictions: pd.DataFrame, split: str) -> dict[str, float]:
    timeline = _timeline_from_predictions(predictions, split=split)
    return {
        "n_unique_timestamps": float(len(timeline)),
        "positive_fraction": float(timeline["target"].mean()),
        **_metrics(timeline["target"].to_numpy(), timeline["probability"].to_numpy()),
    }


def _selected_threshold_lookup(path: Path) -> dict[str, tuple[float, float, float]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out = {}
    for row in df.itertuples(index=False):
        out[str(row.feature_set)] = (
            float(row.watch_threshold),
            float(row.warning_threshold),
            float(row.min_rain_6h_mm),
        )
    return out


@app.command()
def main(
    sequence_dataset: Path = typer.Option(Path("data/processed/hollin_hill/sequence_windows_30min.npz")),
    base_dataset: Path = typer.Option(Path("data/processed/hollin_hill/dl_windows_300s_5min.npz")),
    phase_config: Path = typer.Option(Path("configs/hollin_hill_event_phases.yaml")),
    output_dir: Path = typer.Option(Path("reports/metrics")),
    tables_dir: Path = typer.Option(Path("reports/tables")),
    epochs: int = typer.Option(20),
    batch_size: int = typer.Option(128),
    lr: float = typer.Option(1e-3),
    weight_decay: float = typer.Option(1e-4),
    seed: int = typer.Option(42),
) -> None:
    config = _load_config(phase_config)
    events = config["critical_events"]
    post_peak_start = next(p["start"] for p in config["phase_definitions"] if p["name"] == "post_peak_stabilization")

    base = np.load(base_dataset, allow_pickle=True)
    seq = np.load(sequence_dataset, allow_pickle=True)
    sequence_indices = seq["sequence_indices"].astype("int64")
    base_rain = base["rain_features"].astype("float32")
    rain_sequence = base_rain[sequence_indices]
    rain_final = seq["rain_features"].astype("float32")
    y = seq["target"].astype("int64")
    sections = seq["section"].astype("int64")
    train_idx = np.flatnonzero(np.isin(sections, [1, 2, 3, 4]))
    val_idx = np.flatnonzero(sections == 5)
    test_idx = np.flatnonzero(sections == 6)

    seq_mean = rain_sequence[train_idx].reshape(-1, rain_sequence.shape[-1]).mean(axis=0)
    seq_std = rain_sequence[train_idx].reshape(-1, rain_sequence.shape[-1]).std(axis=0)
    final_mean = rain_final[train_idx].mean(axis=0)
    final_std = rain_final[train_idx].std(axis=0)
    rain_sequence_z = (rain_sequence - seq_mean.reshape(1, 1, -1)) / np.maximum(seq_std.reshape(1, 1, -1), 1e-6)
    rain_final_z = (rain_final - final_mean.reshape(1, -1)) / np.maximum(final_std.reshape(1, -1), 1e-6)

    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    device = detect_device()
    model_specs = {
        "rainfall_mlp": RainMLP(rain_dim=rain_final_z.shape[1]),
        "rainfall_temporal_gru": RainGRU(rain_dim=rain_sequence_z.shape[2]),
    }

    metric_rows = []
    pred_frames = []
    history_rows = []
    for model_name, model in model_specs.items():
        result = _train_model(
            model,
            rain_sequence_z,
            rain_final_z,
            y,
            train_idx,
            val_idx,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )
        result.model.to(device)
        for item in result.history:
            history_rows.append({"model": model_name, **item})
        for split_name, indices in [("validation", val_idx), ("test", test_idx)]:
            ds = RainSequenceDataset(rain_sequence_z, rain_final_z, y, indices)
            prob = _predict(result.model, ds, device, batch_size)
            metrics = _metrics(y[indices], prob)
            metric_rows.append(
                {
                    "feature_set": model_name,
                    "model": model_name,
                    "split": split_name,
                    "n_rows": int(len(indices)),
                    "positive_fraction": float(y[indices].mean()),
                    "best_epoch": int(result.best_epoch),
                    **metrics,
                }
            )
            pred_frames.append(
                pd.DataFrame(
                    {
                        "section": sections[indices],
                        "window_start": seq["window_start"][indices],
                        "window_end": seq["window_end"][indices],
                        "phase": seq["phase"][indices],
                        "target": y[indices],
                        "rain_6h_mm": seq["rain_6h_mm"][indices],
                        "feature_set": model_name,
                        "model": model_name,
                        "split": split_name,
                        "probability": prob,
                    }
                )
            )

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(pred_frames, ignore_index=True)
    history_df = pd.DataFrame(history_rows)
    metrics_path = output_dir / "hollin_hill_rainfall_temporal_ablation_metrics.csv"
    pred_path = output_dir / "hollin_hill_rainfall_temporal_ablation_predictions.csv"
    history_path = output_dir / "hollin_hill_rainfall_temporal_ablation_history.csv"
    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(pred_path, index=False)
    history_df.to_csv(history_path, index=False)

    threshold_rows = []
    selected_rows = []
    burden_rows = []
    for (feature_set, model), group in predictions_df.groupby(["feature_set", "model"]):
        val_rows = []
        for watch in [0.15, 0.25, 0.35, 0.45, 0.55]:
            for high in [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]:
                if high <= watch:
                    continue
                for min_rain in [0.0, 0.5, 1.0]:
                    row = _replay_metrics(
                        group,
                        split="validation",
                        watch_threshold=watch,
                        high_threshold=high,
                        min_rain_6h_mm=min_rain,
                        events=events,
                        post_peak_start=post_peak_start,
                        sample_step_seconds=300.0,
                    )
                    val_rows.append({"feature_set": feature_set, "model": model, **row})
        val_grid = pd.DataFrame(val_rows)
        threshold_rows.append(val_grid)
        selected = _select_operating_point(val_grid)
        test_metrics = _replay_metrics(
            group,
            split="test",
            watch_threshold=float(selected.watch_threshold),
            high_threshold=float(selected.high_threshold),
            min_rain_6h_mm=float(selected.min_rain_6h_mm),
            events=events,
            post_peak_start=post_peak_start,
            sample_step_seconds=300.0,
        )
        selected_rows.append(
            {
                "feature_set": feature_set,
                "model": model,
                "watch_threshold": float(selected.watch_threshold),
                "high_threshold": float(selected.high_threshold),
                "min_rain_6h_mm": float(selected.min_rain_6h_mm),
                "validation_lead_hours_first_high_to_rupture": selected.lead_hours_first_high_to_rupture,
                **test_metrics,
            }
        )
        burden_rows.append({"feature_set": feature_set, "model": model, "source": "rainfall_ablation", **test_metrics})

    threshold_df = pd.concat(threshold_rows, ignore_index=True)
    selected_df = pd.DataFrame(selected_rows)
    threshold_df.to_csv(output_dir / "hollin_hill_rainfall_temporal_ablation_threshold_grid.csv", index=False)
    selected_df.to_csv(output_dir / "hollin_hill_rainfall_temporal_ablation_operating_points.csv", index=False)

    timestamp_rows = []
    for (feature_set, model), group in predictions_df.groupby(["feature_set", "model"]):
        timestamp_rows.append(
            {
                "feature_set": feature_set,
                "model": model,
                "source": "rainfall_ablation",
                "split": "test",
                **_unique_timestamp_metrics(group, split="test"),
            }
        )

    leakage_path = output_dir / "hollin_hill_leakage_control_predictions.csv"
    if leakage_path.exists():
        leakage = pd.read_csv(leakage_path)
        for (feature_set, model), group in leakage.groupby(["feature_set", "model"]):
            timestamp_rows.append(
                {
                    "feature_set": feature_set,
                    "model": model,
                    "source": "logistic_control",
                    "split": "test",
                    **_unique_timestamp_metrics(group, split="test"),
                }
            )
        selected_lookup = _selected_threshold_lookup(output_dir / "hollin_hill_leakage_control_selected_thresholds.csv")
        for (feature_set, model), group in leakage.groupby(["feature_set", "model"]):
            if feature_set not in selected_lookup:
                continue
            watch, high, min_rain = selected_lookup[feature_set]
            burden_rows.append(
                {
                    "feature_set": feature_set,
                    "model": model,
                    "source": "logistic_control",
                    **_replay_metrics(
                        group,
                        split="test",
                        watch_threshold=watch,
                        high_threshold=high,
                        min_rain_6h_mm=min_rain,
                        events=events,
                        post_peak_start=post_peak_start,
                        sample_step_seconds=300.0,
                    ),
                }
            )

    sequence_path = output_dir / "hollin_hill_sequence_predictions.csv"
    if sequence_path.exists():
        sequence_preds = pd.read_csv(sequence_path)
        selected_lookup = _selected_threshold_lookup(output_dir / "hollin_hill_sequence_operating_points.csv")
        for (feature_set, model), group in sequence_preds.groupby(["feature_set", "model"]):
            if feature_set not in selected_lookup:
                continue
            watch, high, min_rain = selected_lookup[feature_set]
            burden_rows.append(
                {
                    "feature_set": feature_set,
                    "model": model,
                    "source": "temporal_cnn_gru",
                    **_replay_metrics(
                        group,
                        split="test",
                        watch_threshold=watch,
                        high_threshold=high,
                        min_rain_6h_mm=min_rain,
                        events=events,
                        post_peak_start=post_peak_start,
                        sample_step_seconds=300.0,
                    ),
                }
            )

    timestamp_df = pd.DataFrame(timestamp_rows)
    burden_df = pd.DataFrame(burden_rows)
    timestamp_df.to_csv(output_dir / "hollin_hill_unique_timestamp_control_metrics.csv", index=False)
    burden_df.to_csv(output_dir / "hollin_hill_alert_burden_metrics.csv", index=False)

    # Also expose compact CSVs for the manuscript table builder.
    metrics_df.to_csv(tables_dir / "table_30_rainfall_temporal_ablation_metrics.csv", index=False)
    selected_df.to_csv(tables_dir / "table_31_rainfall_temporal_ablation_operating_points.csv", index=False)
    timestamp_df.to_csv(tables_dir / "table_32_unique_timestamp_control_metrics.csv", index=False)
    burden_df.to_csv(tables_dir / "table_33_alert_burden_metrics.csv", index=False)

    summary = {
        "caveat": (
            "Rainfall-only MLP and temporal GRU controls use the same section-held-out, same-event split. "
            "They are chronology-confounding diagnostics, not deployable independent validation."
        ),
        "outputs": {
            "metrics": str(metrics_path),
            "predictions": str(pred_path),
            "history": str(history_path),
            "timestamp_metrics": str(output_dir / "hollin_hill_unique_timestamp_control_metrics.csv"),
            "alert_burden": str(output_dir / "hollin_hill_alert_burden_metrics.csv"),
        },
    }
    (output_dir / "hollin_hill_revision_control_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote rainfall-only temporal ablation metrics: {metrics_path}")
    print(f"Wrote unique timestamp metrics: {output_dir / 'hollin_hill_unique_timestamp_control_metrics.csv'}")
    print(f"Wrote alert burden metrics: {output_dir / 'hollin_hill_alert_burden_metrics.csv'}")
    print(metrics_df[metrics_df["split"] == "test"].to_string(index=False))


if __name__ == "__main__":
    app()
