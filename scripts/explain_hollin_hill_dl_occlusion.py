from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import typer

from train_hollin_hill_dl import _make_model
from das_geohazard.models_dl import detect_device

app = typer.Typer()

RAIN_COLUMNS = ["rainfall_mm_30min", "rain_1h_mm", "rain_6h_mm", "rain_24h_mm"]


def _load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = str(checkpoint["model"])
    use_rain = bool(checkpoint["use_rain"])
    rain_dim = 4 if use_rain else 0
    model = _make_model(model_name, rain_dim=rain_dim).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def _predict_one(model: torch.nn.Module, x: np.ndarray, rain: np.ndarray, device: torch.device) -> float:
    with torch.no_grad():
        xb = torch.from_numpy(x.astype("float32", copy=False)).unsqueeze(0).unsqueeze(0).to(device)
        rb = torch.from_numpy(rain.astype("float32", copy=False)).unsqueeze(0).to(device)
        return float(torch.sigmoid(model(xb, rb)).cpu().item())


def _select_sample(
    predictions: pd.DataFrame,
    model_name: str,
    feature_set: str,
    split: str,
    strategy: str,
) -> pd.Series:
    subset = predictions[
        (predictions["model"] == model_name)
        & (predictions["feature_set"] == feature_set)
        & (predictions["split"] == split)
    ].copy()
    if subset.empty:
        raise ValueError(f"No predictions found for {feature_set}/{model_name}/{split}.")
    if strategy == "highest_positive_probability":
        positive = subset[subset["target"] == 1]
        if not positive.empty:
            return positive.sort_values("probability", ascending=False).iloc[0]
    if strategy == "first_high_probability_before_rupture":
        rupture = pd.Timestamp("2021-01-14T03:00:00")
        early = subset[(subset["window_end"] <= rupture) & (subset["probability"] >= 0.55)]
        if not early.empty:
            return early.sort_values("window_end").iloc[0]
    return subset.sort_values("probability", ascending=False).iloc[0]


def _find_dataset_index(payload: np.lib.npyio.NpzFile, sample: pd.Series) -> int:
    section = int(sample["section"])
    window_end = str(pd.Timestamp(sample["window_end"]).isoformat())
    sections = payload["section"].astype(int)
    ends = np.array([pd.Timestamp(value).isoformat() for value in payload["window_end"]])
    matches = np.flatnonzero((sections == section) & (ends == window_end))
    if len(matches) == 0:
        raise ValueError(f"Could not locate sample in tensor dataset: section={section}, window_end={window_end}")
    return int(matches[0])


def _occlusion_map(
    model: torch.nn.Module,
    x: np.ndarray,
    rain: np.ndarray,
    baseline_probability: float,
    device: torch.device,
    patch_time: int,
    patch_channel: int,
    stride_time: int,
    stride_channel: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    importance = np.zeros_like(x, dtype=np.float32)
    counts = np.zeros_like(x, dtype=np.float32)
    rows = []
    for t0 in range(0, x.shape[0], stride_time):
        t1 = min(t0 + patch_time, x.shape[0])
        for c0 in range(0, x.shape[1], stride_channel):
            c1 = min(c0 + patch_channel, x.shape[1])
            occluded = x.copy()
            occluded[t0:t1, c0:c1] = 0.0
            prob = _predict_one(model, occluded, rain, device)
            drop = baseline_probability - prob
            importance[t0:t1, c0:c1] += drop
            counts[t0:t1, c0:c1] += 1.0
            rows.append(
                {
                    "t_start": t0,
                    "t_end": t1,
                    "channel_start": c0,
                    "channel_end": c1,
                    "baseline_probability": baseline_probability,
                    "occluded_probability": prob,
                    "probability_drop": drop,
                }
            )
    importance = importance / np.maximum(counts, 1.0)
    return importance, pd.DataFrame(rows)


def _rain_occlusion(
    model: torch.nn.Module,
    x: np.ndarray,
    rain: np.ndarray,
    baseline_probability: float,
    device: torch.device,
) -> pd.DataFrame:
    rows = []
    for idx, name in enumerate(RAIN_COLUMNS):
        occluded_rain = rain.copy()
        occluded_rain[idx] = 0.0
        prob = _predict_one(model, x, occluded_rain, device)
        rows.append(
            {
                "feature": name,
                "baseline_probability": baseline_probability,
                "occluded_probability": prob,
                "probability_drop": baseline_probability - prob,
            }
        )
    return pd.DataFrame(rows)


def _plot(
    x: np.ndarray,
    importance: np.ndarray,
    rain_importance: pd.DataFrame,
    sample: pd.Series,
    baseline_probability: float,
    output: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw={"height_ratios": [1.1, 1.0]})
    vmax = float(np.nanpercentile(np.abs(x), 99))
    vmax = max(vmax, 1.0)
    im0 = axes[0, 0].imshow(x.T, aspect="auto", origin="lower", cmap="seismic", vmin=-vmax, vmax=vmax)
    axes[0, 0].set_title("Input strain-rate tensor")
    axes[0, 0].set_ylabel("channel sample")
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.85)

    lim = float(np.nanpercentile(np.abs(importance), 99))
    lim = max(lim, 1e-4)
    im1 = axes[0, 1].imshow(importance.T, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=lim)
    axes[0, 1].set_title("Occlusion probability-drop map")
    fig.colorbar(im1, ax=axes[0, 1], shrink=0.85)

    time_importance = importance.mean(axis=1)
    channel_importance = importance.mean(axis=0)
    axes[1, 0].plot(time_importance, color="#7f1d1d", label="time importance")
    axes[1, 0].set_xlabel("time sample")
    axes[1, 0].set_ylabel("mean probability drop")
    ax2 = axes[1, 0].twinx()
    ax2.plot(channel_importance, color="#1d4ed8", alpha=0.75, label="channel importance")
    ax2.set_ylabel("channel mean drop")
    axes[1, 0].grid(True, alpha=0.25)

    rain_plot = rain_importance.sort_values("probability_drop", ascending=True)
    axes[1, 1].barh(rain_plot["feature"], rain_plot["probability_drop"], color="#2563eb")
    axes[1, 1].axvline(0, color="#111827", linewidth=0.8)
    axes[1, 1].set_xlabel("probability drop after feature occlusion")
    axes[1, 1].set_title("Rain/context feature occlusion")
    axes[1, 1].grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        "DL Occlusion Explanation: "
        f"{sample['feature_set']}/{sample['model']} "
        f"window_end={pd.Timestamp(sample['window_end']).isoformat()} "
        f"p={baseline_probability:.3f}",
        fontsize=11,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


@app.command()
def main(
    dataset: Path = typer.Option(Path("data/processed/hollin_hill/dl_windows_300s_5min.npz"), "--dataset"),
    predictions: Path = typer.Option(Path("reports/metrics/hollin_hill_dl_predictions.csv"), "--predictions"),
    checkpoint: Path = typer.Option(
        Path("models/checkpoints/hollin_hill_dl/hybrid_cnn_rain.pt"),
        "--checkpoint",
    ),
    output_dir: Path = typer.Option(Path("reports/figures/hollin_hill_dl_explainability"), "--output-dir"),
    metrics_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_occlusion_importance.csv"),
        "--metrics-output",
    ),
    rain_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_dl_rain_occlusion_importance.csv"),
        "--rain-output",
    ),
    feature_set: str = typer.Option("das_tensor_rain", "--feature-set"),
    model_name: str = typer.Option("hybrid_cnn_rain", "--model"),
    split: str = typer.Option("test", "--split"),
    sample_strategy: str = typer.Option("first_high_probability_before_rupture", "--sample-strategy"),
    patch_time: int = typer.Option(12, "--patch-time", min=1),
    patch_channel: int = typer.Option(12, "--patch-channel", min=1),
    stride_time: int = typer.Option(12, "--stride-time", min=1),
    stride_channel: int = typer.Option(12, "--stride-channel", min=1),
) -> None:
    device = detect_device()
    payload = np.load(dataset, allow_pickle=True)
    predictions_df = pd.read_csv(predictions, parse_dates=["window_start", "window_end"])
    sample = _select_sample(predictions_df, model_name, feature_set, split, sample_strategy)
    idx = _find_dataset_index(payload, sample)
    model, checkpoint_payload = _load_model(checkpoint, device)

    x = payload["x"][idx].astype("float32")
    rain = payload["rain_features"][idx].astype("float32")
    rain_mean = np.asarray(checkpoint_payload["rain_mean"], dtype=np.float32).reshape(-1)
    rain_std = np.asarray(checkpoint_payload["rain_std"], dtype=np.float32).reshape(-1)
    rain = (rain - rain_mean) / np.maximum(rain_std, 1e-6)
    if not bool(checkpoint_payload["use_rain"]):
        rain = np.zeros_like(rain)

    baseline_probability = _predict_one(model, x, rain, device)
    importance, patch_rows = _occlusion_map(
        model,
        x,
        rain,
        baseline_probability,
        device,
        patch_time=patch_time,
        patch_channel=patch_channel,
        stride_time=stride_time,
        stride_channel=stride_channel,
    )
    rain_importance = _rain_occlusion(model, x, rain, baseline_probability, device)
    patch_rows["model"] = model_name
    patch_rows["feature_set"] = feature_set
    patch_rows["split"] = split
    patch_rows["sample_window_end"] = pd.Timestamp(sample["window_end"]).isoformat()
    patch_rows["sample_phase"] = sample["phase"]
    patch_rows["sample_target"] = int(sample["target"])
    rain_importance["model"] = model_name
    rain_importance["feature_set"] = feature_set
    rain_importance["split"] = split
    rain_importance["sample_window_end"] = pd.Timestamp(sample["window_end"]).isoformat()
    rain_importance["sample_phase"] = sample["phase"]
    rain_importance["sample_target"] = int(sample["target"])

    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    rain_output.parent.mkdir(parents=True, exist_ok=True)
    patch_rows.to_csv(metrics_output, index=False)
    rain_importance.to_csv(rain_output, index=False)
    figure_output = output_dir / f"{feature_set}_{model_name}_occlusion.png"
    _plot(x, importance, rain_importance, sample, baseline_probability, figure_output)

    print(f"Wrote DL occlusion patch importance: {metrics_output}")
    print(f"Wrote DL rain occlusion importance: {rain_output}")
    print(f"Wrote DL occlusion figure: {figure_output}")
    print(
        rain_importance[["feature", "baseline_probability", "occluded_probability", "probability_drop"]]
        .sort_values("probability_drop", ascending=False)
        .to_string(index=False)
    )


if __name__ == "__main__":
    app()
