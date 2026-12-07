"""Evaluation metric helpers for classification and cross-validation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = config.CLASSES,
) -> dict:
    """Compute overall, macro, weighted, and per-class classification metrics."""
    labels_list = list(labels)
    acc = float(accuracy_score(y_true, y_pred))

    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_list, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_list, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_list, average=None, zero_division=0
    )

    per_class = {
        lbl: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i, lbl in enumerate(labels_list)
    }

    cm = confusion_matrix(y_true, y_pred, labels=labels_list)
    report_text = classification_report(
        y_true, y_pred, labels=labels_list, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=labels_list, digits=4, zero_division=0, output_dict=True
    )

    return {
        "accuracy": acc,
        "precision_macro": float(prec_m),
        "recall_macro": float(rec_m),
        "f1_macro": float(f1_m),
        "precision_weighted": float(prec_w),
        "recall_weighted": float(rec_w),
        "f1_weighted": float(f1_w),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }


def aggregate_cv_metrics(fold_metrics: list[dict]) -> dict:
    """Aggregate per-fold metrics into mean, std, and formatted mean +/- std strings."""
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    summary: dict[str, dict[str, float | str]] = {}

    for key in keys:
        vals = np.array([m[key] for m in fold_metrics], dtype=float)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[key] = {
            "mean": mean_val,
            "std": std_val,
            "formatted": f"{mean_val:.4f} ± {std_val:.4f}",
            "folds": [float(v) for v in vals],
        }

    return summary
