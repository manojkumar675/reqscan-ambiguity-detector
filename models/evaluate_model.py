"""Evaluate saved models (traditional + DistilBERT) on held-out, handwritten, and user sets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from models.train_distilbert import predict_distilbert
from nlp.ambiguity_rules import analyze_rules
from utils.metrics import compute_classification_metrics
from utils.visualization import plot_confusion_matrix


def _slugify(name: str) -> str:
    return name.lower().replace(" ", "_")


def _load_heldout_split() -> pd.DataFrame:
    manifest_path = config.REPORTS_DIR / "split_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at {manifest_path}. Run models/train_model.py first."
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    full_df = pd.read_csv(config.DATASET_PATH)
    heldout_ids = set(manifest["heldout_test_ids"])
    heldout_df = full_df[full_df["id"].isin(heldout_ids)].reset_index(drop=True)
    if len(heldout_df) != len(heldout_ids):
        raise RuntimeError("Mismatch loading held-out test split IDs.")
    return heldout_df


def _load_user_test_set() -> pd.DataFrame | None:
    """Load data/user_test_set.csv if it exists and contains valid labeled rows."""
    if not config.USER_TEST_PATH.exists():
        return None
    df = pd.read_csv(config.USER_TEST_PATH)
    if df.empty or not {"text", "label"}.issubset(df.columns):
        return None
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["label"].isin(config.CLASSES))].reset_index(
        drop=True
    )
    return df if len(df) > 0 else None


def _save_split_artifacts(
    model_name: str,
    split_name: str,
    split_df: pd.DataFrame,
    metrics: dict,
) -> None:
    slug = _slugify(model_name)
    rep_path = config.REPORTS_DIR / f"classification_report_{split_name}_{slug}.txt"
    with open(rep_path, "w", encoding="utf-8") as rf:
        rf.write(
            f"Model: {model_name} | Split: {split_name} (n={len(split_df)})\n"
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro-F1: {metrics['f1_macro']:.4f}\n\n"
            f"{metrics['classification_report_text']}\n"
        )

    title_map = {
        "heldout_test": "Held-Out Test Split",
        "handwritten_test": "Handwritten Test Set",
        "user_test_set": "User Test Set",
    }
    cm_title = (
        f"{model_name} — {title_map.get(split_name, split_name)} "
        f"(n={len(split_df)}, Macro-F1={metrics['f1_macro']:.3f})"
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        labels=config.CLASSES,
        title=cm_title,
        output_path=config.REPORTS_DIR / f"confusion_matrix_{split_name}_{slug}.png",
    )


def run_evaluation() -> dict:
    """Evaluate all saved models across held-out, handwritten, keyword-light, and user sets."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    heldout_df = _load_heldout_split()
    hw_df = pd.read_csv(config.HANDWRITTEN_TEST_PATH)
    user_df = _load_user_test_set()

    hw_kw_light_df = hw_df[hw_df["avoids_obvious_keywords"] == True].reset_index(drop=True)
    hw_kw_std_df = hw_df[hw_df["avoids_obvious_keywords"] == False].reset_index(drop=True)
    heldout_public_df = heldout_df[heldout_df["source"] == "public"].reset_index(drop=True)
    heldout_synth_df = heldout_df[heldout_df["source"] == "synthetic"].reset_index(drop=True)

    with open(config.MODELS_DIR / config.METADATA_FILENAME, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    default_model_name = metadata.get("default_model_name") or metadata.get(
        "best_model_name"
    )

    splits: dict[str, pd.DataFrame] = {
        "heldout_test": heldout_df,
        "heldout_public": heldout_public_df,
        "heldout_synthetic": heldout_synth_df,
        "handwritten_test": hw_df,
        "handwritten_keyword_light": hw_kw_light_df,
        "handwritten_with_keywords": hw_kw_std_df,
    }
    if user_df is not None:
        splits["user_test_set"] = user_df
        print(f"Found user_test_set.csv with {len(user_df)} valid rows; evaluating automatically.")
    else:
        print("user_test_set.csv has 0 rows; skipping user_test_set evaluation.")

    # Build unified predictor registry (traditional joblib pipelines + optional DistilBERT)
    predictors: dict[str, object] = {}
    for model_name, filename in config.MODEL_FILES.items():
        pipeline = joblib.load(config.MODELS_DIR / filename)
        predictors[model_name] = lambda texts, p=pipeline: p.predict(texts).tolist()

    if (config.DISTILBERT_DIR / "config.json").exists():
        predictors["DistilBERT"] = lambda texts: predict_distilbert(texts)[0]

    evaluation_results: dict[str, dict] = {}
    error_rows: list[dict] = []

    for model_name, predict_fn in predictors.items():
        model_metrics: dict[str, dict] = {}
        for split_name, split_df in splits.items():
            if len(split_df) == 0:
                continue
            y_true = split_df["label"].tolist()
            y_pred = predict_fn(split_df["text"].tolist())
            metrics = compute_classification_metrics(y_true, y_pred)
            model_metrics[split_name] = metrics

            if split_name in {"heldout_test", "handwritten_test", "user_test_set"}:
                _save_split_artifacts(model_name, split_name, split_df, metrics)

            if model_name == default_model_name and split_name == "handwritten_test":
                for idx, row in split_df.iterrows():
                    pred_lbl = y_pred[idx]
                    true_lbl = row["label"]
                    if pred_lbl != true_lbl:
                        rules = analyze_rules(str(row["text"]))
                        error_rows.append(
                            {
                                "id": row["id"],
                                "domain": row["domain"],
                                "avoids_obvious_keywords": bool(
                                    row["avoids_obvious_keywords"]
                                ),
                                "true_label": true_lbl,
                                "predicted_label": pred_lbl,
                                "text": row["text"],
                                "rule_detected_classes": ",".join(rules.issue_classes),
                            }
                        )

        evaluation_results[model_name] = model_metrics

        print(f"\n=== {model_name} ===")
        for s_name in (
            "heldout_test",
            "heldout_public",
            "heldout_synthetic",
            "handwritten_test",
            "handwritten_with_keywords",
            "handwritten_keyword_light",
            "user_test_set",
        ):
            if s_name in model_metrics:
                m = model_metrics[s_name]
                n_rows = len(splits[s_name])
                print(
                    f"  {s_name:26s} (n={n_rows:3d}) | "
                    f"Acc: {m['accuracy']:.4f} | "
                    f"Prec: {m['precision_macro']:.4f} | "
                    f"Rec: {m['recall_macro']:.4f} | "
                    f"Macro-F1: {m['f1_macro']:.4f}"
                )

    with open(
        config.REPORTS_DIR / "evaluation_results.json", "w", encoding="utf-8"
    ) as f:
        json.dump(evaluation_results, f, indent=2)

    pd.DataFrame(error_rows).to_csv(
        config.REPORTS_DIR / "error_analysis_handwritten.csv", index=False
    )
    print(
        f"\nSaved evaluation reports, confusion matrices, and handwritten error analysis "
        f"({len(error_rows)} errors for {default_model_name}) to {config.REPORTS_DIR}."
    )
    return evaluation_results


if __name__ == "__main__":
    run_evaluation()
