"""Heuristic requirement candidate extractor with checkbox selection support.

Identifies candidate software requirements from extracted document pages
without treating every narrative sentence, heading, or table-of-contents line
as a requirement.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

from nlp.preprocessing import get_spacy_nlp


_MODAL_RE = re.compile(
    r"\b(shall|must|should|will|ought to|needs? to|required to|is expected to)\b",
    re.I,
)
_REQ_ID_RE = re.compile(
    r"^(?:(?:REQ|FR|NFR|SR|UR|SYS|SPEC)[-_]?\d+|\[\w+\d+\]|\d+(?:\.\d+){1,4})\s*[:\-.)]?\s+",
    re.I,
)
_BULLET_RE = re.compile(r"^(?:[-*•▪◦]|\([a-zA-Z0-9]+\)|[a-zA-Z0-9]+\))\s+")
_USER_STORY_RE = re.compile(
    r"^as\s+(?:a|an)\s+[^,]+,\s*i\s+(?:want|need|must|should|would like)\b",
    re.I,
)
_TOC_DOTS_RE = re.compile(r"\.{4,}\s*\d*\s*$")
_PAGE_HEADER_RE = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|table of contents|revision history)$", re.I)


def _split_page_blocks(page_text: str) -> list[str]:
    """Split page text into logical lines/paragraphs before sentence segmentation."""
    lines = [ln.strip() for ln in page_text.splitlines()]
    blocks: list[str] = []
    buffer: list[str] = []

    for ln in lines:
        if not ln:
            if buffer:
                blocks.append(" ".join(buffer))
                buffer = []
            continue

        # Start a new block on explicit bullet or requirement-ID prefix
        if _BULLET_RE.match(ln) or _REQ_ID_RE.match(ln):
            if buffer:
                blocks.append(" ".join(buffer))
                buffer = []
            blocks.append(ln)
        else:
            buffer.append(ln)

    if buffer:
        blocks.append(" ".join(buffer))

    return blocks


def _is_non_requirement_noise(text: str) -> bool:
    """Filter headings, TOC entries, page markers, and tiny fragments."""
    if len(text) < 20 or len(text.split()) < 4:
        return True
    if _TOC_DOTS_RE.search(text) or _PAGE_HEADER_RE.match(text.strip()):
        return True
    # Pure title/heading (short, title-cased or ALL CAPS, no terminal punctuation, no modal)
    if (
        len(text.split()) <= 8
        and not text.endswith((".", "!", "?"))
        and not _MODAL_RE.search(text)
        and (text.isupper() or text.istitle())
    ):
        return True
    return False


def _detect_signals(text: str) -> list[str]:
    """Return heuristic requirement cues present in candidate text."""
    signals: list[str] = []
    m_id = _REQ_ID_RE.match(text)
    if m_id:
        signals.append("requirement_id")
    m_bul = _BULLET_RE.match(text)
    if m_bul:
        signals.append("bullet_item")
    m_story = _USER_STORY_RE.match(text)
    if m_story:
        signals.append("user_story")
    m_modal = _MODAL_RE.search(text)
    if m_modal:
        signals.append(f"modal:{m_modal.group(1).lower()}")
    return signals


def extract_requirements(
    source: str | Sequence[dict[str, Any]],
    source_file: str = "input_document",
    default_selected: bool = True,
) -> list[dict[str, Any]]:
    """Extract candidate requirements from raw text or page dictionaries.

    Each returned item carries checkbox-style selection metadata (``selected``)
    plus ``source_file``, ``page_number``, and matched heuristic ``signals``.
    """
    if isinstance(source, str):
        pages = [{"source_file": source_file, "page_number": 1, "text": source}]
    else:
        pages = list(source)

    nlp = get_spacy_nlp()
    candidates: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    counter = 0

    for page in pages:
        page_num = int(page.get("page_number", 1))
        page_file = str(page.get("source_file", source_file))
        page_text = str(page.get("text", "")).strip()
        if not page_text:
            continue

        blocks = _split_page_blocks(page_text)
        for block in blocks:
            # Keep numbered/bulleted single-line items intact if they end cleanly,
            # otherwise segment multi-sentence paragraphs with spaCy.
            if _REQ_ID_RE.match(block) or _BULLET_RE.match(block):
                segments = [block]
            else:
                doc = nlp(block)
                segments = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

            for seg in segments:
                cleaned = re.sub(r"\s+", " ", seg).strip()
                if _is_non_requirement_noise(cleaned):
                    continue

                signals = _detect_signals(cleaned)
                if not signals:
                    continue

                # Bullet items without modals/IDs/user-story must contain an action verb
                if signals == ["bullet_item"]:
                    seg_doc = nlp(_BULLET_RE.sub("", cleaned))
                    has_verb = any(tok.pos_ == "VERB" for tok in seg_doc)
                    if not has_verb:
                        continue

                dedup_key = cleaned.lower()
                if dedup_key in seen_texts:
                    continue
                seen_texts.add(dedup_key)

                counter += 1
                candidates.append(
                    {
                        "candidate_id": f"CAND-{counter:04d}",
                        "text": cleaned,
                        "source_file": page_file,
                        "page_number": page_num,
                        "signals": signals,
                        "selected": bool(default_selected),
                    }
                )

    return candidates


def filter_selected_candidates(
    candidates: Sequence[dict[str, Any]],
    selected_ids: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return candidates approved via checkbox selection.

    If ``selected_ids`` is provided, overrides item ``selected`` flags using
    that explicit ID set; otherwise filters by ``item['selected'] is True``.
    """
    if selected_ids is not None:
        id_set = set(selected_ids)
        return [c for c in candidates if c.get("candidate_id") in id_set]
    return [c for c in candidates if bool(c.get("selected", False))]
