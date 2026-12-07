"""Unit tests for context-aware nlp/ambiguity_rules.py."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nlp.ambiguity_rules import analyze_rules


def test_detects_all_required_categories_with_exact_offsets() -> None:
    text = (
        "The user-friendly portal must respond quickly for multiple users "
        "and provide high performance with minimum delay if necessary."
    )
    res = analyze_rules(text)
    matched_lower = {f.matched_text.lower() for f in res.findings}

    assert "user-friendly" in matched_lower
    assert "quickly" in matched_lower
    assert "multiple users" in matched_lower
    assert "high performance" in matched_lower
    assert "minimum delay" in matched_lower
    assert "if necessary" in matched_lower

    # Every character offset must slice the original string verbatim
    for finding in res.findings:
        assert text[finding.start_char : finding.end_char] == finding.matched_text


def test_detects_vague_subjective_and_unclear_condition_terms() -> None:
    text = (
        "Normally the system should efficiently and adequately render a good, "
        "simple, convenient, attractive layout under suitable conditions or when required."
    )
    res = analyze_rules(text)
    matched_lower = {f.matched_text.lower() for f in res.findings}

    for expected in (
        "normally",
        "efficiently",
        "adequately",
        "good",
        "simple",
        "convenient",
        "attractive",
        "under suitable conditions",
        "when required",
    ):
        assert expected in matched_lower


def test_spacy_context_mitigates_quickly_when_quantified() -> None:
    bare = analyze_rules("The system should respond quickly.")
    quantified = analyze_rules("The system shall respond quickly within 2 seconds.")

    bare_q = [f for f in bare.findings if f.matched_text.lower() == "quickly"]
    quant_q = [f for f in quantified.findings if f.matched_text.lower() == "quickly"]

    assert len(bare_q) == 1 and bare_q[0].severity == "high"
    assert bare_q[0].context_mitigated is False

    assert len(quant_q) == 1 and quant_q[0].severity == "low"
    assert quant_q[0].context_mitigated is True
    assert "2 seconds" in quant_q[0].context_note


def test_quantified_users_not_flagged_as_unquantified() -> None:
    res = analyze_rules("The application should support 500 concurrent users.")
    assert not any(
        f.rule_group == "unquantified_expressions" for f in res.findings
    )
    assert any("500 concurrent users" in q.matched_text.lower() for q in res.quantified_evidence)


def test_detects_multi_issue_and_reports_secondary_separately() -> None:
    text = (
        "The analytics dashboard shall load quickly and feature an intuitive, "
        "attractive layout if necessary."
    )
    res = analyze_rules(text)

    assert "Incomplete" in res.issue_classes
    assert "Subjective" in res.issue_classes
    assert "Vague" in res.issue_classes

    secondary = res.secondary_issues("Incomplete")
    sec_cats = {item["category"] for item in secondary}
    assert sec_cats == {"Subjective", "Vague"}


def test_detects_quantified_evidence_for_clear_requirements() -> None:
    text = (
        "All medical backups must complete within 30 minutes using AES-256-GCM "
        "with 99.9% reliability per ISO 9001."
    )
    res = analyze_rules(text)
    matched = [m.matched_text.lower() for m in res.quantified_evidence]
    assert any("30 minutes" in m for m in matched)
    assert any("aes-256-gcm" in m for m in matched)
    assert any("99.9%" in m for m in matched)
    assert any("iso 9001" in m for m in matched)
