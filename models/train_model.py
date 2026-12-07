"""Train and cross-validate requirement ambiguity classification models.

Enforces strict leakage control:
1. Splits ``data/requirements_dataset.csv`` into 80% train and 20% held-out test
   using ``StratifiedGroupKFold`` over ``pattern_group`` so sentences sharing a
   template/pattern never appear in both sets.
2. Runs 5-fold ``StratifiedGroupKFold`` cross-validation strictly inside the
   80% training split, fitting word + char TF-IDF inside each fold.
3. Calibrates Linear SVM using ``CalibratedClassifierCV`` (Platt scaling) so
   predicted probabilities are genuinely calibrated.
4. Evaluates statistical closeness within 1 standard deviation across CV folds
   before designating any default model (never declares a single winner when
   differences fall within CV noise).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from models.features import build_classifier_pipeline
from nlp.preprocessing import clean_text, preprocess_batch
from utils.metrics import aggregate_cv_metrics, compute_classification_metrics


def get_candidate_models() -> dict[str, object]:
    """Instantiate candidate models with calibrated Linear SVM probabilities."""
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=config.RANDOM_SEED,
        ),
        "Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(
                C=1.0,
                max_iter=5000,
                class_weight="balanced",
                random_state=config.RANDOM_SEED,
            ),
            cv=5,
            method="sigmoid",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.RANDOM_SEED,
        ),
    }


def make_group_train_test_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split df into 80% train / 20% held-out test without pattern_group leakage."""
    splitter = StratifiedGroupKFold(
        n_splits=config.OUTER_N_SPLITS,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )
    train_idx, test_idx = next(
        splitter.split(df["text"], df["label"], df["pattern_group"])
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df["pattern_group"]) & set(test_df["pattern_group"])
    if overlap:
        raise RuntimeError(
            f"Pattern group leakage detected between train and test: {overlap}"
        )

    return train_df, test_df


def _prepare_feature_frame(texts: pd.Series) -> pd.DataFrame:
    """Compute stateless cleaned and lemmatized columns for CV efficiency."""
    raw = texts.astype(str).tolist()
    cleaned = [clean_text(t) for t in raw]
    processed = preprocess_batch(cleaned)
    return pd.DataFrame({"cleaned_text": cleaned, "processed_text": processed})


def _analyze_statistical_significance(cv_results: dict[str, dict]) -> dict:
    """Compare models against the highest CV macro-F1 mean within 1 standard deviation."""
    ranked = sorted(
        cv_results.keys(),
        key=lambda m: cv_results[m]["f1_macro"]["mean"],
        reverse=True,
    )
    top_model = ranked[0]
    top_mean = float(cv_results[top_model]["f1_macro"]["mean"])
    top_std = float(cv_results[top_model]["f1_macro"]["std"])
    top_folds = np.asarray(cv_results[top_model]["f1_macro"]["folds"], dtype=float)

    within_1_sd: list[str] = [top_model]
    pairwise: dict[str, dict] = {}

    for m in ranked[1:]:
        m_mean = float(cv_results[m]["f1_macro"]["mean"])
        m_std = float(cv_results[m]["f1_macro"]["std"])
        m_folds = np.asarray(cv_results[m]["f1_macro"]["folds"], dtype=float)
        mean_diff = top_mean - m_mean
        paired_diff_std = float(np.std(top_folds - m_folds, ddof=1)) if len(top_folds) > 1 else 0.0
        pooled_ref_std = max(top_std, m_std)
        is_within_1_sd = mean_diff <= pooled_ref_std

        if is_within_1_sd:
            within_1_sd.append(m)

        pairwise[m] = {
            "mean_diff_from_top": float(mean_diff),
            "reference_1_sd": float(pooled_ref_std),
            "paired_fold_diff_std": paired_diff_std,
            "within_1_sd": bool(is_within_1_sd),
        }

    clear_winner = len(within_1_sd) == 1
    if clear_winner:
        note = (
            f"{top_model} leads all candidates by more than 1 CV standard deviation "
            f"({top_mean:.4f} ± {top_std:.4f})."
        )
    else:
        note = (
            "Top models are within 1 standard deviation of each other in 5-fold CV "
            f"({', '.join(within_1_sd)}); differences are within CV noise, so no single "
            f"model is claimed statistically best. {top_model} is saved as the default tie-break artifact."
        )

    return {
        "top_point_estimate_model": top_model,
        "clear_winner": clear_winner,
        "within_1_sd_models": within_1_sd,
        "pairwise_vs_top": pairwise,
        "selection_note": note,
    }


def run_training() -> dict:
    """Execute split, 5-fold CV, calibration, statistical check, and artifact saving."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(config.DATASET_PATH)
    train_df, test_df = make_group_train_test_split(df)

    split_manifest = {
        "random_seed": config.RANDOM_SEED,
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "heldout_test_rows": int(len(test_df)),
        "pattern_group_overlap": 0,
        "train_label_counts": train_df["label"].value_counts().to_dict(),
        "heldout_test_label_counts": test_df["label"].value_counts().to_dict(),
        "train_source_counts": train_df["source"].value_counts().to_dict(),
        "heldout_test_source_counts": test_df["source"].value_counts().to_dict(),
        "train_ids": train_df["id"].tolist(),
        "heldout_test_ids": test_df["id"].tolist(),
    }
    with open(config.REPORTS_DIR / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    print(
        f"Split complete | Train: {len(train_df)} rows {split_manifest['train_label_counts']} | "
        f"Held-out Test: {len(test_df)} rows {split_manifest['heldout_test_label_counts']}"
    )

    X_train_df = _prepare_feature_frame(train_df["text"])
    y_train = train_df["label"].to_numpy()
    groups_train = train_df["pattern_group"].to_numpy()

    cv = StratifiedGroupKFold(
        n_splits=config.CV_N_SPLITS,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )

    candidates = get_candidate_models()
    cv_results: dict[str, dict] = {}
    cv_summary_rows: list[dict] = []

    for model_name, base_clf in candidates.items():
        fold_metrics: list[dict] = []
        for fold_idx, (tr_idx, val_idx) in enumerate(
            cv.split(X_train_df, y_train, groups_train)
        ):
            assert not (set(groups_train[tr_idx]) & set(groups_train[val_idx])), (
                f"CV fold {fold_idx} has pattern_group overlap!"
            )

            pipeline = build_classifier_pipeline(clone(base_clf))
            pipeline.fit(X_train_df.iloc[tr_idx], y_train[tr_idx])
            y_val_pred = pipeline.predict(X_train_df.iloc[val_idx])
            metrics = compute_classification_metrics(y_train[val_idx], y_val_pred)
            fold_metrics.append(metrics)

        agg = aggregate_cv_metrics(fold_metrics)
        cv_results[model_name] = agg

        cv_summary_rows.append(
            {
                "model": model_name,
                "accuracy_mean": agg["accuracy"]["mean"],
                "accuracy_std": agg["accuracy"]["std"],
                "accuracy": agg["accuracy"]["formatted"],
                "precision_macro_mean": agg["precision_macro"]["mean"],
                "precision_macro_std": agg["precision_macro"]["std"],
                "precision_macro": agg["precision_macro"]["formatted"],
                "recall_macro_mean": agg["recall_macro"]["mean"],
                "recall_macro_std": agg["recall_macro"]["std"],
                "recall_macro": agg["recall_macro"]["formatted"],
                "f1_macro_mean": agg["f1_macro"]["mean"],
                "f1_macro_std": agg["f1_macro"]["std"],
                "f1_macro": agg["f1_macro"]["formatted"],
            }
        )
        print(
            f"[5-Fold CV] {model_name:20s} | "
            f"Acc: {agg['accuracy']['formatted']} | "
            f"Prec: {agg['precision_macro']['formatted']} | "
            f"Rec: {agg['recall_macro']['formatted']} | "
            f"Macro-F1: {agg['f1_macro']['formatted']}"
        )

    stat_summary = _analyze_statistical_significance(cv_results)
    default_model_name = stat_summary["top_point_estimate_model"]

    # Fit final models on full 80% training split and persist via joblib
    for model_name, base_clf in candidates.items():
        final_pipeline = build_classifier_pipeline(clone(base_clf))
        final_pipeline.fit(X_train_df, y_train)

        out_path = config.MODELS_DIR / config.MODEL_FILES[model_name]
        joblib.dump(final_pipeline, out_path, compress=3)

        if model_name == default_model_name:
            best_path = config.MODELS_DIR / config.BEST_MODEL_FILENAME
            joblib.dump(final_pipeline, best_path, compress=3)

    metadata = {
        "random_seed": config.RANDOM_SEED,
        "classes": config.CLASSES,
        "default_model_name": default_model_name,
        "clear_winner": stat_summary["clear_winner"],
        "within_1_sd_models": stat_summary["within_1_sd_models"],
        "pairwise_vs_top": stat_summary["pairwise_vs_top"],
        "selection_criterion": "5-fold StratifiedGroupKFold CV mean macro-F1 on training split",
        "selection_note": stat_summary["selection_note"],
        "default_cv_f1_macro": cv_results[default_model_name]["f1_macro"]["mean"],
        "model_files": config.MODEL_FILES,
        "default_model_file": config.BEST_MODEL_FILENAME,
        "train_rows": int(len(train_df)),
        "heldout_test_rows": int(len(test_df)),
    }
    with open(config.MODELS_DIR / config.METADATA_FILENAME, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(config.REPORTS_DIR / "cv_results.json", "w", encoding="utf-8") as f:
        json.dump(cv_results, f, indent=2)

    pd.DataFrame(cv_summary_rows).to_csv(
        config.REPORTS_DIR / "cv_summary.csv", index=False
    )

    print(f"\nSaved all models to {config.MODELS_DIR}.")
    print(f"Selection summary: {stat_summary['selection_note']}")
    return {"cv_results": cv_results, "metadata": metadata}


if __name__ == "__main__":
    run_training()
