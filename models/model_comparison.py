"""Aggregate CV and test metrics across models (including DistilBERT) with 1-SD checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from utils.visualization import plot_model_comparison, plot_per_class_f1


def run_comparison() -> pd.DataFrame:
    """Build CSV/Markdown comparison tables and comparison charts in reports/."""
    cv_path = config.REPORTS_DIR / "cv_results.json"
    eval_path = config.REPORTS_DIR / "evaluation_results.json"
    meta_path = config.MODELS_DIR / config.METADATA_FILENAME

    if not cv_path.exists() or not eval_path.exists():
        raise FileNotFoundError(
            "Missing cv_results.json or evaluation_results.json. "
            "Run models/train_model.py and models/evaluate_model.py first."
        )

    with open(cv_path, "r", encoding="utf-8") as f:
        cv_results = json.load(f)
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_results = json.load(f)
    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    distilbert_summary = {}
    db_sum_path = config.DISTILBERT_DIR / "distilbert_training_summary.json"
    if db_sum_path.exists():
        with open(db_sum_path, "r", encoding="utf-8") as f:
            distilbert_summary = json.load(f)

    # Traditional CV models sorted in canonical order + DistilBERT if evaluated
    model_order = list(config.MODEL_FILES.keys())
    if "DistilBERT" in eval_results:
        model_order.append("DistilBERT")

    within_1_sd_models = set(metadata.get("within_1_sd_models", []))
    has_user_set = any("user_test_set" in eval_results[m] for m in model_order if m in eval_results)

    rows: list[dict] = []
    per_class_heldout_rows: list[dict] = []
    per_class_hw_rows: list[dict] = []

    for model_name in model_order:
        if model_name not in eval_results:
            continue
        ev_m = eval_results[model_name]
        cv_m = cv_results.get(model_name)

        ho = ev_m["heldout_test"]
        ho_pub = ev_m.get("heldout_public", {})
        ho_syn = ev_m.get("heldout_synthetic", {})
        hw = ev_m["handwritten_test"]
        hw_kw = ev_m["handwritten_with_keywords"]
        hw_kl = ev_m["handwritten_keyword_light"]
        usr = ev_m.get("user_test_set", {})

        if cv_m is not None:
            cv_acc = cv_m["accuracy"]["formatted"]
            cv_prec = cv_m["precision_macro"]["formatted"]
            cv_rec = cv_m["recall_macro"]["formatted"]
            cv_f1 = cv_m["f1_macro"]["formatted"]
            cv_f1_mean = cv_m["f1_macro"]["mean"]
            cv_f1_std = cv_m["f1_macro"]["std"]
            sd_status = "Yes" if model_name in within_1_sd_models else "No"
        else:
            # DistilBERT uses an internal validation split rather than 5-fold CV
            val_f1 = distilbert_summary.get("best_val_f1_macro")
            cv_acc = "N/A (single split)"
            cv_prec = "N/A"
            cv_rec = "N/A"
            cv_f1 = f"Val: {val_f1:.4f}" if val_f1 is not None else "N/A"
            cv_f1_mean = float("nan")
            cv_f1_std = 0.0
            sd_status = "Single-split (not in CV)"

        row = {
            "model": model_name,
            "cv_accuracy": cv_acc,
            "cv_precision_macro": cv_prec,
            "cv_recall_macro": cv_rec,
            "cv_f1_macro": cv_f1,
            "cv_f1_macro_mean": cv_f1_mean,
            "cv_f1_macro_std": cv_f1_std,
            "within_1_sd_of_top_cv": sd_status,
            "heldout_accuracy": ho["accuracy"],
            "heldout_f1_macro": ho["f1_macro"],
            "heldout_public_f1_macro": ho_pub.get("f1_macro", 0.0),
            "heldout_synthetic_f1_macro": ho_syn.get("f1_macro", 0.0),
            "handwritten_accuracy": hw["accuracy"],
            "handwritten_f1_macro": hw["f1_macro"],
            "handwritten_std_f1_macro": hw_kw["f1_macro"],
            "keyword_light_accuracy": hw_kl["accuracy"],
            "keyword_light_f1_macro": hw_kl["f1_macro"],
        }
        if has_user_set:
            row["user_test_accuracy"] = usr.get("accuracy", 0.0)
            row["user_test_f1_macro"] = usr.get("f1_macro", 0.0)
        rows.append(row)

        for cls in config.CLASSES:
            per_class_heldout_rows.append(
                {
                    "model": model_name,
                    "class": cls,
                    "f1": ho["per_class"][cls]["f1"],
                }
            )
            per_class_hw_rows.append(
                {
                    "model": model_name,
                    "class": cls,
                    "f1": hw["per_class"][cls]["f1"],
                }
            )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    plot_model_comparison(
        comp_df, config.REPORTS_DIR / "model_comparison_chart.png"
    )
    plot_per_class_f1(
        pd.DataFrame(per_class_heldout_rows),
        "Per-Class F1 Comparison on Held-Out Test Split (n=160)",
        config.REPORTS_DIR / "per_class_f1_heldout.png",
    )
    plot_per_class_f1(
        pd.DataFrame(per_class_hw_rows),
        "Per-Class F1 Comparison on Separate Handwritten Test Set (n=80)",
        config.REPORTS_DIR / "per_class_f1_handwritten.png",
    )

    # Render Markdown summary with explicit 1-SD statistical interpretation
    selection_note = metadata.get(
        "selection_note",
        "Check pairwise CV differences against 1 standard deviation before selecting a winner.",
    )
    md_lines = [
        "# Model Comparison Report",
        "",
        "## 1. 5-Fold Stratified Group Cross-Validation (Training Split, n=640)",
        "",
        f"> **Statistical Comparison Note:** {selection_note}",
        "",
        "| Model | Accuracy (mean ± std) | Macro Precision | Macro Recall | Macro-F1 (mean ± std) | Within 1 SD of Top CV? |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['cv_accuracy']} | {r['cv_precision_macro']} | "
            f"{r['cv_recall_macro']} | {r['cv_f1_macro']} | {r['within_1_sd_of_top_cv']} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Held-Out Test Split (n=160) & Separate Handwritten Test Set (n=80)",
            "",
            "| Model | Held-Out Acc | Held-Out F1 | Held-Out Public F1 | Held-Out Synthetic F1 | Handwritten Acc | Handwritten F1 | Keyword-Light Acc (n=32) | Keyword-Light F1 (n=32) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['heldout_accuracy']:.4f} | {r['heldout_f1_macro']:.4f} | "
            f"{r['heldout_public_f1_macro']:.4f} | {r['heldout_synthetic_f1_macro']:.4f} | "
            f"{r['handwritten_accuracy']:.4f} | {r['handwritten_f1_macro']:.4f} | "
            f"{r['keyword_light_accuracy']:.4f} | {r['keyword_light_f1_macro']:.4f} |"
        )

    if has_user_set:
        md_lines.extend(
            [
                "",
                "## 3. User-Provided Real-World Test Set (`data/user_test_set.csv`)",
                "",
                "| Model | User Test Accuracy | User Test Macro-F1 |",
                "|---|---|---|",
            ]
        )
        for r in rows:
            md_lines.append(
                f"| {r['model']} | {r.get('user_test_accuracy', 0.0):.4f} | {r.get('user_test_f1_macro', 0.0):.4f} |"
            )

    md_lines.extend(
        [
            "",
            "## Keyword-Memorization Sanity Check",
            "",
            "The handwritten test set includes 32 requirements (`avoids_obvious_keywords=True`, 8 per class) written without standard lexical triggers (such as *quickly*, *efficiently*, *user-friendly*, *attractive*, *if necessary*, *when required*, *etc.*, or *TBD*). Comparing overall handwritten Macro-F1 vs. `Keyword-Light F1` quantifies reliance on surface cue keywords versus broader linguistic context.",
            "",
        ]
    )

    md_path = config.REPORTS_DIR / "model_comparison.md"
    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines))

    print(f"Saved model comparison report & charts to {config.REPORTS_DIR}")
    return comp_df


if __name__ == "__main__":
    run_comparison()
