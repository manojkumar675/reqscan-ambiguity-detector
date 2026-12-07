"""Unit tests for nlp/preprocessing.py."""

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nlp.preprocessing import (
    analyze_text,
    clean_text,
    preprocess_batch,
    preprocess_text,
)


def test_clean_text_normalizes_quotes_dashes_and_preserves_units() -> None:
    raw = "  \u201cThe system\u2014shall respond within 30 seconds at 99.5% uptime.\u201d  "
    cleaned = clean_text(raw)
    assert cleaned == "The system-shall respond within 30 seconds at 99.5% uptime."


def test_clean_text_raises_on_non_string() -> None:
    with pytest.raises(TypeError):
        clean_text(123)  # type: ignore[arg-type]


def test_preserves_negations_modals_and_conditional_cues() -> None:
    sample = "The user must not export records unless several conditions are met."
    res = analyze_text(sample)
    lemmas = set(res["lemmas"])

    assert "must" in lemmas
    assert "not" in lemmas
    assert "unless" in lemmas
    assert "several" in lemmas
    # Standard non-preserved stopword "the" should be removed
    assert "the" not in lemmas


def test_handles_contracted_negation_and_pos_tags() -> None:
    sample = "The gateway shouldn't drop packets if valid certificates exist."
    res = analyze_text(sample)
    assert "not" in res["lemmas"]
    assert "should" in res["lemmas"]
    assert "if" in res["lemmas"]
    assert len(res["pos_tags"]) == len(res["tokens"]) == len(res["lemmas"])
    assert all(len(triple) == 3 for triple in res["pos_tags"])
    assert "VERB" in res["pos_sequence"] or "AUX" in res["pos_sequence"]


def test_preprocess_batch_matches_single_and_handles_empty() -> None:
    texts = [
        "All passwords must use AES-256 encryption.",
        "",
        "The portal should be fast and attractive.",
    ]
    batch_out = preprocess_batch(texts)
    single_out = [preprocess_text(t) for t in texts]
    assert batch_out == single_out
    assert batch_out[1] == ""
