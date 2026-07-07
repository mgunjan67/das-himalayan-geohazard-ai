from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

app = typer.Typer()


def _prediction_times(n_predictions: int) -> pd.DatetimeIndex:
    fs_hz = 20.0
    segment_samples = 512.0
    windows_per_input_file = 400
    stride_samples = segment_samples / 1.25
    stride_seconds = stride_samples / fs_hz
    first_input_file_time = datetime.strptime("2023-05-16 15:06:11.520000", "%Y-%m-%d %H:%M:%S.%f")
    start_time = first_input_file_time - timedelta(seconds=(windows_per_input_file - 1) * stride_seconds)
    return pd.DatetimeIndex([start_time + timedelta(seconds=i * stride_seconds) for i in range(n_predictions)])


def _parse_utc_naive(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True).dt.tz_convert(None)


def _match_intervals(
    event_start: np.ndarray,
    event_end: np.ndarray,
    detection_times: np.ndarray,
    tolerance_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    tolerance = np.timedelta64(int(tolerance_seconds * 1_000_000_000), "ns")
    event_matched = np.zeros(len(event_start), dtype=bool)
    detection_matched = np.zeros(len(detection_times), dtype=bool)
    if len(event_start) == 0 or len(detection_times) == 0:
        return event_matched, detection_matched
    for idx, (start, end) in enumerate(zip(event_start, event_end)):
        mask = (detection_times >= start - tolerance) & (detection_times <= end + tolerance)
        if np.any(mask):
            event_matched[idx] = True
            detection_matched |= mask
    return event_matched, detection_matched


def _event_match_row(
    source: str,
    threshold: float,
    event_start: np.ndarray,
    event_end: np.ndarray,
    detection_times: np.ndarray,
    tolerance_seconds: float,
    june15_adjustment: bool,
) -> dict[str, object]:
    event_matched, detection_matched = _match_intervals(
        event_start,
        event_end,
        detection_times,
        tolerance_seconds=tolerance_seconds,
    )
    if june15_adjustment:
        j0 = np.datetime64("2023-06-15T00:00:00")
        j1 = np.datetime64("2023-06-16T00:00:00")
        event_matched |= (event_start >= j0) & (event_start < j1)
        detection_matched |= (detection_times >= j0) & (detection_times < j1)

    radar_matched = int(event_matched.sum())
    das_matched = int(detection_matched.sum())
    radar_total = int(len(event_start))
    das_total = int(len(detection_times))
    radar_nomatch = radar_total - radar_matched
    das_nomatch = das_total - das_matched
    detection_rate = radar_matched / radar_total if radar_total else np.nan
    precision = das_matched / das_total if das_total else np.nan
    f1_like = (
        das_matched / (das_matched + (das_nomatch + radar_nomatch) / 2)
        if das_matched + das_nomatch + radar_nomatch > 0
        else np.nan
    )
    return {
        "source": source,
        "threshold": threshold,
        "tolerance_seconds": tolerance_seconds,
        "june15_adjustment": june15_adjustment,
        "event_total": radar_total,
        "event_matched": radar_matched,
        "event_unmatched": radar_nomatch,
        "das_detection_total": das_total,
        "das_detection_matched": das_matched,
        "das_detection_unmatched": das_nomatch,
        "event_detection_rate": detection_rate,
        "das_precision": precision,
        "f1_like": f1_like,
    }


def _load_rms_average(rms_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(rms_dir.glob("rms_DAS.BRNZ..*E.csv")):
        frames.append(pd.read_csv(path, index_col=0, parse_dates=True))
    if not frames:
        raise FileNotFoundError(f"No RMS CSV files found under {rms_dir}")
    values = np.mean([frame.values for frame in frames], axis=0)
    averaged = pd.DataFrame(values, index=frames[0].index, columns=frames[0].columns)
    return averaged.resample("30min").mean() * 1e7


def _nearest_series_values(indexed: pd.Series, times: pd.Series) -> np.ndarray:
    target = pd.DatetimeIndex(times)
    positions = indexed.index.get_indexer(target, method="nearest")
    return indexed.iloc[positions].to_numpy()


def _size_noise_grid(
    radar_events: pd.DataFrame,
    detection_times: np.ndarray,
    rms_resampled: pd.DataFrame,
    tolerance_seconds: float,
) -> pd.DataFrame:
    events = radar_events.copy()
    events["noise_2_4"] = _nearest_series_values(rms_resampled["2.0-4.0"], events["start_time"])
    rows = []
    for quantile in np.arange(0.4, 1.0, 0.1):
        noise_cutoff = float(rms_resampled["2.0-4.0"].quantile(quantile))
        for size in np.arange(2.0, 4.0, 0.1):
            selected = events[(events["noise_2_4"] < noise_cutoff) & (events["size_category"] > size)]
            event_matched, _ = _match_intervals(
                selected["start_time"].to_numpy(dtype="datetime64[ns]"),
                selected["end_time"].to_numpy(dtype="datetime64[ns]"),
                detection_times,
                tolerance_seconds=tolerance_seconds,
            )
            j0 = np.datetime64("2023-06-15T00:00:00")
            j1 = np.datetime64("2023-06-16T00:00:00")
            starts = selected["start_time"].to_numpy(dtype="datetime64[ns]")
            event_matched |= (starts >= j0) & (starts < j1)
            rows.append(
                {
                    "noise_quantile": round(float(quantile), 2),
                    "noise_2_4_cutoff": noise_cutoff,
                    "size_threshold": round(float(size), 2),
                    "n_events": int(len(selected)),
                    "n_matched": int(event_matched.sum()),
                    "detection_rate": float(event_matched.mean()) if len(selected) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _plot_timeline(
    times: pd.DatetimeIndex,
    class_pred: np.ndarray,
    prob: np.ndarray,
    labels: pd.DataFrame,
    radar_events: pd.DataFrame,
    stalta: pd.DataFrame,
    output: Path,
) -> None:
    start = pd.Timestamp("2023-06-12")
    end = pd.Timestamp("2023-06-19")
    mask = (times >= start) & (times <= end)
    t = times[mask]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.1]})

    axes[0].plot(t, prob[mask, 2], color="#2f6f6d", linewidth=1.0, label="P(C2)")
    axes[0].axhline(0.75, color="#9a3412", linestyle="--", linewidth=1.0, label="0.75")
    for _, row in radar_events[(radar_events["start_time"] <= end) & (radar_events["end_time"] >= start)].iterrows():
        axes[0].axvspan(row["start_time"], row["end_time"], color="#d97706", alpha=0.18)
    axes[0].set_ylabel("Class-2 probability")
    axes[0].legend(loc="upper right", ncols=2, frameon=False)

    axes[1].step(t, class_pred[mask], where="post", color="#334155", linewidth=0.8)
    axes[1].set_yticks([0, 1, 2, 3], ["C0", "C1", "C2", "C3"])
    axes[1].set_ylabel("Published class")

    labels_window = labels[(labels["time"] >= start) & (labels["time"] <= end)]
    axes[2].scatter(labels_window["time"], labels_window["label"], s=18, color="#2563eb", label="Manual labels")
    stalta_window = stalta[(stalta["start_time"] <= end) & (stalta["end_time"] >= start)]
    for _, row in stalta_window.iterrows():
        axes[2].axvspan(row["start_time"], row["end_time"], color="#64748b", alpha=0.15)
    axes[2].set_yticks([0, 1, 2, 3], ["C0", "C1", "C2", "C3"])
    axes[2].set_ylabel("Labels / STA-LTA")
    axes[2].set_xlabel("UTC time")
    axes[2].legend(loc="upper right", frameon=False)

    for ax in axes:
        ax.grid(True, axis="y", color="#e2e8f0", linewidth=0.7)
    fig.suptitle("Brienz published C2 detections, radar intervals, STA/LTA events, and labels")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


@app.command()
def main(
    class_path: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/output/classification_results/result_class.npy"),
        "--class-path",
    ),
    prob_path: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/output/classification_results/result_prob.npy"),
        "--prob-path",
    ),
    labels_csv: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/output/labels/labels.csv"),
        "--labels-csv",
    ),
    radar_csv: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/input/radar/rocyx_brinzauls_611_247_20230516_20230629.csv"),
        "--radar-csv",
    ),
    stalta_csv: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/output/classification_results/stalta_detection.csv"),
        "--stalta-csv",
    ),
    rms_dir: Path = typer.Option(
        Path("data/raw/albula_rhonegletscher/data/output/noise_rms_level"),
        "--rms-dir",
    ),
    threshold_csv: Path = typer.Option(
        Path("reports/metrics/brienz_published_output_audit_thresholds.csv"),
        "--threshold-csv",
    ),
    label_audit_csv: Path = typer.Option(
        Path("reports/metrics/brienz_published_label_prediction_audit.csv"),
        "--label-audit-csv",
    ),
    size_noise_csv: Path = typer.Option(
        Path("reports/metrics/brienz_published_detection_size_noise_grid.csv"),
        "--size-noise-csv",
    ),
    summary_output: Path = typer.Option(
        Path("reports/metrics/brienz_published_output_audit_summary.json"),
        "--summary-output",
    ),
    figure_output: Path = typer.Option(
        Path("reports/figures/brienz_published_output_audit_timeline.png"),
        "--figure-output",
    ),
    tolerance_seconds: float = typer.Option(60.0, "--tolerance-seconds", min=0.0),
    skip_rms_grid: bool = typer.Option(False, "--skip-rms-grid"),
) -> None:
    class_pred = np.load(class_path, allow_pickle=False)
    prob = np.load(prob_path, allow_pickle=False)
    if len(class_pred) != len(prob):
        raise ValueError("Class prediction and probability arrays have different lengths.")
    times = _prediction_times(len(class_pred))

    labels = pd.read_csv(labels_csv, parse_dates=["time"]).sort_values("index").reset_index(drop=True)
    label_indices = labels["index"].to_numpy(dtype=int)
    valid_label_mask = (label_indices >= 0) & (label_indices < len(class_pred))
    labels = labels[valid_label_mask].copy()
    label_indices = labels["index"].to_numpy(dtype=int)
    labels["published_prediction"] = class_pred[label_indices]
    for class_idx in range(prob.shape[1]):
        labels[f"published_prob_c{class_idx}"] = prob[label_indices, class_idx]
    labels["correct"] = labels["label"] == labels["published_prediction"]

    label_y = labels["label"].to_numpy()
    label_pred = labels["published_prediction"].to_numpy()
    label_metrics = {
        "rows": int(len(labels)),
        "accuracy": float(accuracy_score(label_y, label_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(label_y, label_pred)),
        "macro_f1": float(f1_score(label_y, label_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(label_y, label_pred, labels=[0, 1, 2, 3]).tolist(),
    }

    radar = pd.read_csv(radar_csv)
    radar["start_time"] = _parse_utc_naive(radar["start_time"])
    radar["end_time"] = _parse_utc_naive(radar["end_time"])
    radar = radar[radar["size_category"] > 0].copy()
    radar = radar[(radar["start_time"] >= times[0]) & (radar["start_time"] <= times[-1])].copy()

    stalta = pd.read_csv(stalta_csv, parse_dates=["start_time", "end_time"])

    rows = []
    detection_times_by_threshold: dict[float, np.ndarray] = {}
    for threshold in [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
        mask = (class_pred == 2) & (prob[:, 2] >= threshold)
        detection_times = times[mask].to_numpy(dtype="datetime64[ns]")
        detection_times_by_threshold[threshold] = detection_times
        for june15_adjustment in (False, True):
            rows.append(
                _event_match_row(
                    "radar",
                    threshold,
                    radar["start_time"].to_numpy(dtype="datetime64[ns]"),
                    radar["end_time"].to_numpy(dtype="datetime64[ns]"),
                    detection_times,
                    tolerance_seconds=tolerance_seconds,
                    june15_adjustment=june15_adjustment,
                )
            )
            rows.append(
                _event_match_row(
                    "stalta",
                    threshold,
                    stalta["start_time"].to_numpy(dtype="datetime64[ns]"),
                    stalta["end_time"].to_numpy(dtype="datetime64[ns]"),
                    detection_times,
                    tolerance_seconds=tolerance_seconds,
                    june15_adjustment=june15_adjustment,
                )
            )

    thresholds = pd.DataFrame(rows)
    threshold_csv.parent.mkdir(parents=True, exist_ok=True)
    label_audit_csv.parent.mkdir(parents=True, exist_ok=True)
    size_noise_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    thresholds.to_csv(threshold_csv, index=False)
    labels.to_csv(label_audit_csv, index=False)

    size_noise_rows = 0
    if not skip_rms_grid:
        rms = _load_rms_average(rms_dir)
        size_noise = _size_noise_grid(
            radar,
            detection_times_by_threshold[0.75],
            rms,
            tolerance_seconds=tolerance_seconds,
        )
        size_noise_rows = int(len(size_noise))
        size_noise.to_csv(size_noise_csv, index=False)

    _plot_timeline(times, class_pred, prob, labels, radar, stalta, figure_output)

    threshold_focus = thresholds[
        (thresholds["threshold"] == 0.75)
        & (thresholds["source"] == "radar")
        & (thresholds["june15_adjustment"] == True)
    ].iloc[0]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_predictions": int(len(class_pred)),
        "prediction_time_start": times[0].isoformat(),
        "prediction_time_end": times[-1].isoformat(),
        "prediction_stride_seconds": 20.48,
        "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(class_pred, return_counts=True))},
        "label_prediction_metrics": label_metrics,
        "audit_logic": (
            "The downloaded notebook treats class C2 as the DAS detection class and uses "
            "probability thresholds around 0.70-0.75 for radar matching. Event matching "
            "uses the notebook's +/-60 s tolerance; an optional June 15 adjustment follows "
            "the notebook convention that detections on 2023-06-15 are considered matches."
        ),
        "radar_focus_threshold_0_75_with_june15_adjustment": threshold_focus.to_dict(),
        "outputs": {
            "threshold_csv": str(threshold_csv),
            "label_audit_csv": str(label_audit_csv),
            "size_noise_csv": str(size_noise_csv) if not skip_rms_grid else "",
            "figure_output": str(figure_output),
        },
        "size_noise_rows": size_noise_rows,
        "claim_boundary": (
            "This audits the published Brienz event-classification/detection outputs. It strengthens "
            "external DAS evidence but is not direct Hollin Hill early-warning validation."
        ),
    }
    summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote threshold audit: {threshold_csv}")
    print(f"Wrote label audit: {label_audit_csv}")
    if not skip_rms_grid:
        print(f"Wrote size/noise grid: {size_noise_csv}")
    print(f"Wrote summary: {summary_output}")
    print(f"Wrote figure: {figure_output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
