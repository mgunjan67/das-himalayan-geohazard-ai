"""Label utilities."""

from __future__ import annotations

import numpy as np


BACKGROUND_LABELS = {"background", "noise", "normal", "none", "0"}


def normalize_label(label: object) -> str:
    if isinstance(label, bytes):
        label = label.decode("utf-8", errors="replace")
    return str(label).strip().lower().replace(" ", "_")


def encode_labels(labels: np.ndarray) -> tuple[np.ndarray, list[str]]:
    normalized = np.asarray([normalize_label(x) for x in labels])
    classes = sorted(set(normalized))
    mapping = {label: idx for idx, label in enumerate(classes)}
    return np.asarray([mapping[x] for x in normalized], dtype=int), classes
