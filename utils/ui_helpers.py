"""Shared Streamlit UI helpers, resource caching, badges, and report builders."""

from __future__ import annotations

import html
import io
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from models.predict import predict_requirement


# Accessible class indicators: border + translucent tint + text prefix (light/dark safe)
CLASS_STYLES: dict[str, dict[str, str]] = {
    "Clear": {
        "tag": "CLEAR",
        "bg": "rgba(34, 139, 34, 0.16)",
        "border": "#2e8b57",
        "desc": "Measurable, testable, and unambiguous",
    },
    "Vague": {
        "tag": "VAGUE",
        "bg": "rgba(217, 119, 6, 0.18)",
        "border": "#d97706",
        "desc": "Uses unquantified or unmeasurable scalar terms",
    },
    "Subjective": {
        "tag": "SUBJECTIVE",
        "bg": "rgba(124, 58, 237, 0.18)",
        "border": "#7c3aed",
        "desc": "Depends on personal judgment or aesthetic opinion",
    },
    "Incomplete": {
        "tag": "INCOMPLETE",
        "bg": "rgba(220, 38, 38, 0.18)",
        "border": "#dc2626",
        "desc": "Omits trigger conditions, actors, thresholds, or scope",
    },
}

CONFIDENCE_TYPE_LABELS: dict[str, str] = {
    "calibrated_probability": "calibrated probability",
    "softmax_probability": "softmax probability",
    "probability": "probability",
    "decision_score_estimate": "decision-score estimate (not a probability)",
    "deterministic_label": "deterministic label score (not a probability)",
}


def configure_page(title: str, icon: str = "🔍") -> None:
    """Safely configure Streamlit page settings for both multipage and standalone runs."""
    try:
        st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def render_disclaimer() -> None:
    """Display the mandatory human-review decision-support notice."""
    st.info(
        "**Decision Support Notice:** Predictions and suggested rewrites are "
        "decision support and need human review."
    )


def get_available_models_info() -> tuple[list[str], bool, str | None]:
    """Return available model names, DistilBERT presence flag, and optional notice."""
    available: list[str] = []
    for name, fname in config.MODEL_FILES.items():
        if (config.MODELS_DIR / fname).exists():
            available.append(name)

    distilbert_ready = (config.DISTILBERT_DIR / "config.json").exists()
    notice: str | None = None
    if distilbert_ready:
        available.append("DistilBERT")
    else:
        notice = (
            "DistilBERT option hidden: fine-tuned weights were not found in "
            "`models/distilbert/`. Run `python models/train_distilbert.py` to enable it."
        )
    return available, distilbert_ready, notice


@st.cache_resource(show_spinner="Loading trained model into cache...")
def load_cached_model(model_name: str) -> Any:
    """Load and cache sklearn pipelines or DistilBERT weights across UI clicks."""
    if model_name == "DistilBERT":
        if not (config.DISTILBERT_DIR / "config.json").exists():
            raise FileNotFoundError(
                f"DistilBERT directory not found at {config.DISTILBERT_DIR}."
            )
        from models.train_distilbert import _load_distilbert_bundle

        return _load_distilbert_bundle(str(config.DISTILBERT_DIR.resolve()))

    if model_name not in config.MODEL_FILES:
        raise ValueError(f"Unknown model name: {model_name}")
    model_path = config.MODELS_DIR / config.MODEL_FILES[model_name]
    if not model_path.exists():
        raise FileNotFoundError(f"Model file missing: {model_path}")
    return joblib.load(model_path)


def predict_with_cached_model(text: str, model_name: str) -> dict[str, Any]:
    """Run unified prediction using Streamlit's cached model resource."""
    bundle = load_cached_model(model_name)
    return predict_requirement(text, model_name=model_name, preloaded_bundle=bundle)


def format_confidence_type(confidence_type: str, is_probability: bool) -> str:
    """Return human-readable confidence calibration type."""
    label = CONFIDENCE_TYPE_LABELS.get(confidence_type, confidence_type)
    if not is_probability and "not a probability" not in label:
        label = f"{label} (not a probability)"
    return label


def format_confidence_display(
    confidence: float, confidence_type: str, is_probability: bool
) -> str:
    """Format confidence score with its explicit confidence_type."""
    readable_type = format_confidence_type(confidence_type, is_probability)
    if is_probability:
        return f"{confidence * 100:.1f}% ({readable_type})"
    return f"{confidence:.3f} ({readable_type})"


def render_class_badge(label: str) -> str:
    """Render an accessible HTML status badge with text tag and border."""
    style = CLASS_STYLES.get(
        label,
        {"tag": label.upper(), "bg": "rgba(100,116,139,0.18)", "border": "#64748b", "desc": ""},
    )
    safe_label = html.escape(label)
    safe_tag = html.escape(style["tag"])
    return (
        f'<span style="display:inline-block;padding:0.25rem 0.65rem;'
        f'border-radius:0.35rem;border:1.5px solid {style["border"]};'
        f'background:{style["bg"]};font-weight:700;font-size:0.95rem;">'
        f'[{safe_tag}] {safe_label}</span>'
    )


def render_highlighted_text(text: str, rule_findings: Sequence[dict[str, Any]]) -> str:
    """Highlight matched rule spans using exact character offsets safely escaped."""
    if not rule_findings:
        return (
            '<div style="padding:0.75rem;border-radius:0.4rem;'
            'border:1px solid rgba(128,128,128,0.35);line-height:1.6;">'
            f"{html.escape(text)}</div>"
        )

    ordered = sorted(rule_findings, key=lambda f: (int(f["start_char"]), int(f["end_char"])))
    parts: list[str] = []
    cursor = 0

    for finding in ordered:
        start = max(cursor, int(finding["start_char"]))
        end = min(len(text), int(finding["end_char"]))
        if end <= start:
            continue

        if start > cursor:
            parts.append(html.escape(text[cursor:start]))

        cat = str(finding.get("category", "Vague"))
        sev = str(finding.get("severity", "high")).upper()
        style = CLASS_STYLES.get(cat, CLASS_STYLES["Vague"])
        span_txt = html.escape(text[start:end])
        reason = html.escape(str(finding.get("reason", "")))
        parts.append(
            f'<mark title="{cat} ({sev}): {reason}" '
            f'style="background:{style["bg"]};color:inherit;'
            f'border-bottom:2px solid {style["border"]};'
            f'padding:0.05rem 0.25rem;border-radius:0.2rem;font-weight:600;">'
            f'{span_txt} <span style="font-size:0.75em;opacity:0.85;">'
            f'[{html.escape(cat)}|{sev}]</span></mark>'
        )
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return (
        '<div style="padding:0.75rem;border-radius:0.4rem;'
        'border:1px solid rgba(128,128,128,0.35);line-height:1.7;">'
        + "".join(parts)
        + "</div>"
    )


def build_document_csv_bytes(results: Sequence[dict[str, Any]]) -> bytes:
    """Serialize document analysis results into UTF-8 CSV bytes."""
    rows = []
    for r in results:
        findings_str = "; ".join(
            f"{f['matched_text']} [{f['category']}|{f['severity']}]"
            for f in r.get("rule_findings", [])
        )
        suggestions_str = " | ".join(
            f"{s['label']}: {s['template']}" for s in r.get("suggestions", [])
        )
        rows.append(
            {
                "candidate_id": r.get("candidate_id", ""),
                "source_file": r.get("source_file", ""),
                "page_number": r.get("page_number", 1),
                "requirement_text": r["text"],
                "predicted_class": r["predicted_label"],
                "confidence": round(float(r["confidence"]), 4),
                "confidence_type": format_confidence_type(
                    r["confidence_type"], r["confidence_is_probability"]
                ),
                "model_used": r["model_used"],
                "rule_findings": findings_str or "None",
                "suggested_improvements_example_needs_validation": suggestions_str or "None",
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def build_document_html_bytes(
    results: Sequence[dict[str, Any]], source_filename: str
) -> bytes:
    """Build a standalone HTML report for analyzed document requirements."""
    safe_src = html.escape(source_filename)
    table_rows: list[str] = []
    for r in results:
        findings_html = "<br>".join(
            f"<b>{html.escape(f['matched_text'])}</b> ({html.escape(f['category'])}, {html.escape(f['severity'])})"
            for f in r.get("rule_findings", [])
        ) or "None"
        sug_html = "<br>".join(
            f"<em>{html.escape(s['label'])}:</em> {html.escape(s['template'])}"
            for s in r.get("suggestions", [])
        ) or "None"
        conf_str = format_confidence_display(
            float(r["confidence"]), r["confidence_type"], r["confidence_is_probability"]
        )
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(str(r.get('page_number', '')))}</td>"
            f"<td>{html.escape(r['text'])}</td>"
            f"<td><b>{html.escape(r['predicted_label'])}</b></td>"
            f"<td>{html.escape(conf_str)}</td>"
            f"<td>{findings_html}</td>"
            f"<td>{sug_html}</td>"
            "</tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Requirement Ambiguity Report - {safe_src}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2937; }}
  h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .note {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 14px; margin: 14px 0; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>Software Requirement Ambiguity Report</h1>
  <p><strong>Source Document:</strong> {safe_src} | <strong>Requirements Analyzed:</strong> {len(results)}</p>
  <div class="note"><strong>Notice:</strong> Predictions and suggested rewrites are decision support and need human review.</div>
  <table>
    <thead>
      <tr>
        <th>Page</th>
        <th>Requirement</th>
        <th>Model Prediction</th>
        <th>Confidence</th>
        <th>Rule-Based Findings</th>
        <th>Example Rewrite Templates (Need Human Validation)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(table_rows)}
    </tbody>
  </table>
</body>
</html>"""
    return html_doc.encode("utf-8")


@st.cache_data(show_spinner=False)
def load_saved_evaluation_artifacts() -> dict[str, Any]:
    """Read saved CV, evaluation, metadata, and DistilBERT summary files from disk."""
    data: dict[str, Any] = {}
    paths = {
        "cv_results": config.REPORTS_DIR / "cv_results.json",
        "evaluation_results": config.REPORTS_DIR / "evaluation_results.json",
        "split_manifest": config.REPORTS_DIR / "split_manifest.json",
        "metadata": config.MODELS_DIR / config.METADATA_FILENAME,
        "distilbert_summary": config.DISTILBERT_DIR / "distilbert_training_summary.json",
    }
    for key, p in paths.items():
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data[key] = json.load(f)
        else:
            data[key] = None

    comp_csv = config.REPORTS_DIR / "model_comparison.csv"
    data["comparison_df"] = pd.read_csv(comp_csv) if comp_csv.exists() else None
    return data
