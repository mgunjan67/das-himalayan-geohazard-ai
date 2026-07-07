"""Plotting helpers for DAS notebooks and scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_waterfall(data: np.ndarray, title: str = "DAS waterfall", output: str | Path | None = None):
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(data.T, aspect="auto", origin="lower", cmap="seismic", interpolation="nearest")
    ax.set_xlabel("Time sample")
    ax.set_ylabel("Channel")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Amplitude")
    fig.tight_layout()
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160)
    return fig, ax


def plot_traces(data: np.ndarray, channels: list[int], output: str | Path | None = None):
    fig, ax = plt.subplots(figsize=(10, 4))
    for channel in channels:
        channel = int(np.clip(channel, 0, data.shape[1] - 1))
        trace = data[:, channel]
        ax.plot(trace + 3 * channels.index(channel), label=f"ch {channel}", linewidth=0.8)
    ax.legend(ncol=4)
    ax.set_xlabel("Time sample")
    ax.set_title("Selected DAS channels")
    fig.tight_layout()
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160)
    return fig, ax
