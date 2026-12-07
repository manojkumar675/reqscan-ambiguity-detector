"""Unified inference API combining ML prediction, rule findings, and suggestions."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from nlp.ambiguity_rules import analyze_rules
from nlp.preprocessing import analyze_text
from nlp.suggestion_engine import generate_suggestions


def _available_model_names() -> list[str]:
    names = list(config.MODEL_FILES.keys())
    if (config.DISTILBERT_DIR / "config.json").exists():
        names.append("DistilBERT")
    return names


@lru_cache(maxsize=5)
def load_model_bundle(model_name: str | None = None) -> tuple[Any, str]:
    """Load and cache a saved model (joblib pipeline or DistilBERT) plus display name."""
    metadata_path = config.MODELS_DIR / config.METADATA_FILENAME
    default_name = "Default Model"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            default_name = meta.get("default_model_name") or meta.get(
                "best_model_name", default_name
            )

    if model_name is None:
        model_path = config.MODELS_DIR / config.BEST_MODEL_FILENAME
        if not model_path.exists():
            raise FileNotFoundError(
                f"Saved model not found at {model_path}. Run models/train_model.py first."
            )
        return joblib.load(model_path), default_name

    if model_name == "DistilBERT":
        if not (config.DISTILBERT_DIR / "config.json").exists():
            raise FileNotFoundError(
                f"DistilBERT model not found at {config.DISTILBERT_DIR}. "
                "Run models/train_distilbert.py first."
            )
        return "DISTILBERT", "DistilBERT"

    if model_name not in config.MODEL_FILES:
        raise ValueError(
            f"Unknown model_name {model_name!r}. Choose from {_available_model_names()}"
        )

    model_path = config.MODELS_DIR / config.MODEL_FILES[model_name]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run models/train_model.py first."
        )
    return joblib.load(model_path), model_name


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _get_sklearn_scores(
    pipeline: Any, text: str
) -> tuple[str, dict[str, float], str, bool]:
    """Return predicted label, score map, confidence_type, and probability flag."""
    classes = list(pipeline.classes_)
    clf = pipeline.named_steps.get("clf") if hasattr(pipeline, "named_steps") else pipeline

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([text])[0]
        pred_label = str(classes[int(np.argmax(probs))])
        if isinstance(clf, CalibratedClassifierCV):
            conf_type = "calibrated_probability"
        else:
            conf_type = "probability"
        is_prob = True
    elif hasattr(pipeline, "decision_function"):
        margins = np.asarray(pipeline.decision_function([text])[0], dtype=float)
        probs = _softmax(margins)
        pred_label = str(pipeline.predict([text])[0])
        conf_type = "decision_score_estimate"
        is_prob = False
    else:
        pred_label = str(pipeline.predict([text])[0])
        probs = np.array([1.0 if c == pred_label else 0.0 for c in classes], dtype=float)
        conf_type = "deterministic_label"
        is_prob = False

    return (
        pred_label,
        {str(cls): float(prob) for cls, prob in zip(classes, probs)},
        conf_type,
        is_prob,
    )


def _predict_distilbert_with_bundle(
    text: str,
    tokenizer: Any,
    model: Any,
    device: Any,
) -> tuple[str, dict[str, float]]:
    """Run single-text DistilBERT inference using a preloaded/cached bundle."""
    import torch
    from nlp.preprocessing import clean_text

    cleaned = clean_text(text)
    encoded = tokenizer(
        [cleaned],
        truncation=True,
        padding="max_length",
        max_length=config.DISTILBERT_MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.no_grad():
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    pred_label = config.ID_TO_LABEL[int(np.argmax(probs))]
    class_probs = {
        config.ID_TO_LABEL[i]: float(probs[i]) for i in range(len(config.CLASSES))
    }
    return pred_label, class_probs


def predict_requirement(
    text: str,
    model_name: str | None = None,
    preloaded_bundle: Any = None,
) -> dict[str, Any]:
    """Unified inference API: ML prediction + calibrated confidence + rule findings + suggestions.

    Rule findings are returned separately from ML predictions, include exact
    character offsets against ``text``, and drive template-based suggestions.
    Pass ``preloaded_bundle`` (e.g., from Streamlit ``st.cache_resource``) to
    avoid reloading model weights across UI interactions.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str requirement, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("Requirement text must not be empty or whitespace-only.")

    prep_info = analyze_text(text)
    if not prep_info["cleaned_text"]:
        raise ValueError("Requirement text contains no valid content after cleaning.")

    if preloaded_bundle is not None:
        resolved_name = model_name or "Cached Model"
        bundle = preloaded_bundle
    else:
        bundle, resolved_name = load_model_bundle(model_name)

    if bundle == "DISTILBERT":
        from models.train_distilbert import predict_distilbert

        labels, prob_mat = predict_distilbert([text])
        predicted_label = labels[0]
        class_probs = {
            config.ID_TO_LABEL[i]: float(prob_mat[0][i])
            for i in range(len(config.CLASSES))
        }
        confidence_type = "softmax_probability"
        confidence_is_probability = True
    elif isinstance(bundle, tuple) and len(bundle) == 3:
        # Cached (tokenizer, model, device) tuple from st.cache_resource
        tokenizer, hf_model, device = bundle
        predicted_label, class_probs = _predict_distilbert_with_bundle(
            text, tokenizer, hf_model, device
        )
        confidence_type = "softmax_probability"
        confidence_is_probability = True
    else:
        (
            predicted_label,
            class_probs,
            confidence_type,
            confidence_is_probability,
        ) = _get_sklearn_scores(bundle, prep_info["cleaned_text"])

    confidence = float(class_probs.get(predicted_label, 0.0))

    # Context-aware rule engine (kept strictly separate from ML predictions)
    rule_result = analyze_rules(text)
    rule_findings = [f.to_dict() for f in rule_result.findings]
    secondary = rule_result.secondary_issues(predicted_label)
    suggestions = generate_suggestions(
        rule_result.findings, predicted_class=predicted_label
    )

    return {
        "text": text,
        "cleaned_text": prep_info["cleaned_text"],
        "processed_text": prep_info["processed_text"],
        "tokens": prep_info["tokens"],
        "pos_tags": prep_info["pos_tags"],
        "predicted_label": predicted_label,
        "confidence": confidence,
        "confidence_type": confidence_type,
        "confidence_is_probability": confidence_is_probability,
        "class_probabilities": class_probs,
        "rule_findings": rule_findings,
        "rule_detected_classes": rule_result.issue_classes,
        "secondary_issues": secondary,
        "quantified_evidence": [q.to_dict() for q in rule_result.quantified_evidence],
        "suggestions": suggestions,
        "model_used": resolved_name,
    }


def predict_batch(
    texts: Sequence[str],
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Run unified prediction across a sequence of requirement strings."""
    return [predict_requirement(t, model_name=model_name) for t in texts]


if __name__ == "__main__":
    samples = sys.argv[1:] or [
        "The system should respond quickly.",
        "The application should display the dashboard within 2 seconds for 95% of requests under 500 concurrent users.",
        "The portal should load quickly and provide an intuitive user-friendly dashboard.",
        "The system shall archive old records if necessary.",
    ]
    for item in samples:
        res = predict_requirement(item)
        print(
            f"\nInput: {res['text']}\n"
            f"  Prediction: {res['predicted_label']} "
            f"(conf={res['confidence']:.3f}, type={res['confidence_type']}, model={res['model_used']})\n"
            f"  Rule findings ({len(res['rule_findings'])}): {res['rule_findings']}\n"
            f"  Suggestions ({len(res['suggestions'])}): "
            f"{[s['template'] for s in res['suggestions']]}"
        )
