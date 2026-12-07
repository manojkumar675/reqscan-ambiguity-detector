"""NLP preprocessing pipeline using spaCy for cleaning, tokenization,
stopword handling (preserving negations, modals, and boundary cues),
lemmatization, and POS tagging.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Iterable

import spacy
from spacy.language import Language

import config


_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
}


def clean_text(text: str) -> str:
    """Normalize punctuation, quotes, wrapping quotes, and whitespace.

    Preserves numeric values, percentage signs, units, and hyphens because
    they carry critical measurability cues (e.g., ``30 seconds``, ``AES-256``).
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    cleaned = text.strip()
    for src, dst in _UNICODE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)

    # Strip symmetric outer quotes sometimes present in CSV exports
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        cleaned = cleaned[1:-1].strip()

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


@lru_cache(maxsize=1)
def get_spacy_nlp() -> Language:
    """Load and cache the spaCy English pipeline (NER disabled for speed)."""
    try:
        return spacy.load(config.SPACY_MODEL, disable=["ner"])
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{config.SPACY_MODEL}' is not installed. "
            f"Install it with: python -m spacy download {config.SPACY_MODEL}"
        ) from exc


def _should_keep_token(token: spacy.tokens.Token) -> bool:
    """Decide whether a spaCy token should survive stopword and punctuation filtering."""
    if token.is_space:
        return False

    raw_lower = token.text.lower()
    lemma_lower = token.lemma_.lower()

    # Keep percentage and currency symbols attached to measurable constraints
    if raw_lower in {"%", "$"}:
        return True

    if token.is_punct:
        return False

    # Preserve negations, modals, conditionals, and quantifiers even if in stop list
    if (
        raw_lower in config.PRESERVED_STOPWORDS
        or lemma_lower in config.PRESERVED_STOPWORDS
    ):
        return True

    # Keep content words, numbers, and symbols
    if token.is_stop:
        return False

    return bool(re.search(r"[a-zA-Z0-9%]", raw_lower))


def _extract_doc_features(doc: spacy.tokens.Doc, cleaned: str) -> dict[str, Any]:
    """Extract tokens, lemmas, POS tags, and processed text from a parsed spaCy Doc."""
    tokens: list[str] = []
    lemmas: list[str] = []
    pos_tags: list[tuple[str, str, str]] = []

    for token in doc:
        if not _should_keep_token(token):
            continue

        raw_lower = token.text.lower()
        lemma_lower = token.lemma_.lower()

        # Normalize contracted negations and modal contractions cleanly
        if raw_lower in {"n't", "not"} or lemma_lower == "not":
            norm_lemma = "not"
        elif raw_lower == "ca" and lemma_lower == "can":
            norm_lemma = "can"
        elif raw_lower == "wo" and lemma_lower == "will":
            norm_lemma = "will"
        elif token.like_num or token.pos_ == "NUM":
            # Keep exact token for unit/range discrimination while exposing digits
            norm_lemma = raw_lower
        elif lemma_lower in {"-pron-", ""}:
            norm_lemma = raw_lower
        else:
            norm_lemma = lemma_lower

        tokens.append(raw_lower)
        lemmas.append(norm_lemma)
        pos_tags.append((token.text, norm_lemma, token.pos_))

    pos_sequence = " ".join(pos for _, _, pos in pos_tags)
    processed_text = " ".join(lemmas)

    return {
        "cleaned_text": cleaned,
        "tokens": tokens,
        "lemmas": lemmas,
        "pos_tags": pos_tags,
        "pos_sequence": pos_sequence,
        "processed_text": processed_text,
    }


def analyze_text(text: str) -> dict[str, Any]:
    """Run full cleaning, tokenization, stopword filtering, lemmatization, and POS tagging."""
    cleaned = clean_text(text)
    if not cleaned:
        return {
            "cleaned_text": "",
            "tokens": [],
            "lemmas": [],
            "pos_tags": [],
            "pos_sequence": "",
            "processed_text": "",
        }

    nlp = get_spacy_nlp()
    doc = nlp(cleaned)
    return _extract_doc_features(doc, cleaned)


def preprocess_text(text: str) -> str:
    """Preprocess a single requirement string into space-joined lemmas."""
    return analyze_text(text)["processed_text"]


def preprocess_batch(texts: Iterable[str], batch_size: int = 64) -> list[str]:
    """Batch-preprocess requirement texts efficiently via ``nlp.pipe``."""
    cleaned_list = [clean_text(t) for t in texts]
    if not cleaned_list:
        return []

    nlp = get_spacy_nlp()
    results: list[str] = []
    for cleaned, doc in zip(
        cleaned_list, nlp.pipe(cleaned_list, batch_size=batch_size)
    ):
        if not cleaned:
            results.append("")
        else:
            results.append(_extract_doc_features(doc, cleaned)["processed_text"])
    return results
