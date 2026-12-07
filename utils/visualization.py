"""Visualization utilities for confusion matrices and model comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    labels: Sequence[str],
    title: str,
    output_path: str | Path,
) -> Path:
    """Save a crisp annotated confusion matrix heatmap showing counts and row %."""
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_arr.astype(float),
        row_sums,
        out=np.zeros_like(cm_arr, dtype=float),
        where=row_sums > 0,
    )

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=list(labels),
        yticklabels=list(labels),
        cbar_kws={"label": "Row Recall"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save grouped bar chart comparing Macro-F1 across CV, held-out, handwritten, and keyword-light."""
    metric_cols = [
        ("cv_f1_macro_mean", "cv_f1_macro_std", "5-Fold CV"),
        ("heldout_f1_macro", None, "Held-Out Test Split"),
        ("handwritten_f1_macro", None, "Handwritten Test Set"),
        ("keyword_light_f1_macro", None, "Keyword-Light Sanity Check"),
    ]

    models = comparison_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.19
    colors = ["#2b5c8f", "#3a8fb7", "#e07a5f", "#81b29a"]

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=150)
    for idx, (col, err_col, label) in enumerate(metric_cols):
        vals = comparison_df[col].to_numpy(dtype=float)
        # Skip plotting a 5-Fold CV bar for single-split models where NaN is passed
        plot_vals = np.where(np.isnan(vals), 0.0, vals)
        errs = (
            comparison_df[err_col].to_numpy(dtype=float)
            if err_col and err_col in comparison_df.columns
            else None
        )
        offset = (idx - (len(metric_cols) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            plot_vals,
            width=width,
            label=label,
            color=colors[idx],
            edgecolor="white",
            linewidth=0.6,
        )
        if errs is not None:
            for bar, val, err in zip(bars, vals, errs):
                if not np.isnan(val) and err > 0:
                    ax.errorbar(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height(),
                        yerr=err,
                        fmt="none",
                        ecolor="black",
                        capsize=3,
                        linewidth=1.2,
                    )
        for i, (bar, val) in enumerate(zip(bars, vals)):
            if np.isnan(val):
                continue
            err_pad = float(errs[i]) if (errs is not None and errs[i] > 0) else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + err_pad + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Macro-F1 Score", fontsize=11, fontweight="bold")
    ax.set_title(
        "Model Comparison Across CV, Held-Out Split, Handwritten & Keyword-Light Sets",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=9)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_class_f1(
    per_class_df: pd.DataFrame,
    title: str,
    output_path: str | Path,
) -> Path:
    """Save grouped bar chart of per-class F1 scores across models."""
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    sns.barplot(
        data=per_class_df,
        x="class",
        y="f1",
        hue="model",
        palette="Set2",
        ax=ax,
    )
    ax.set_ylim(0.0, 1.16)
    ax.set_xlabel("Requirement Ambiguity Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("F1 Score", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Model", loc="upper center", ncol=3, frameon=True, fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
