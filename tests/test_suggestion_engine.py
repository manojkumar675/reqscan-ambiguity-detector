"""Unit tests for template-based nlp/suggestion_engine.py."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nlp.ambiguity_rules import analyze_rules
from nlp.suggestion_engine import generate_suggestions


def test_suggestions_include_placeholders_validation_label_and_assumptions() -> None:
    rules = analyze_rules(
        "The system must respond quickly for multiple users if necessary."
    )
    suggestions = generate_suggestions(rules.findings, predicted_class="Incomplete")

    assert len(suggestions) >= 3
    for sug in suggestions:
        assert "human validation" in sug["label"].lower()
        assert "[" in sug["template"] and "]" in sug["template"]
        assert len(sug["assumptions"]) >= 1
        assert "validate" in sug["validation_note"].lower()


def test_fallback_suggestion_when_ml_predicts_ambiguity_without_rule_hit() -> None:
    suggestions = generate_suggestions([], predicted_class="Vague")
    assert len(suggestions) == 1
    assert suggestions[0]["issue_category"] == "Vague"
    assert "human validation" in suggestions[0]["label"].lower()
    assert len(suggestions[0]["assumptions"]) >= 2
