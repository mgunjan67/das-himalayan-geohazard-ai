"""Evaluation helpers."""

from __future__ import annotations

from typing import Any

from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def classification_metrics(y_true, y_pred, labels=None) -> dict[str, Any]:
    label_ids = list(range(len(labels))) if labels else None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_ids).tolist() if label_ids else confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=label_ids, target_names=labels, zero_division=0, output_dict=True) if labels else classification_report(y_true, y_pred, zero_division=0, output_dict=True),
    }
