"""Context-aware rule-based ambiguity detector with character offsets.

Uses spaCy POS tags and dependency parsing alongside pattern matching so
context is accounted for (e.g., 'quickly' in a sentence with an explicit
number + unit receives reduced severity, bare 'secure' without concrete
protocols is flagged, and proper nouns / quantified phrases like '500 users'
are handled accurately).

Rule findings remain strictly separate from ML classifier predictions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from nlp.preprocessing import get_spacy_nlp


_CHAR_NORM_MAP: dict[str, str] = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
}


def _normalize_preserve_offsets(text: str) -> str:
    """Apply strictly 1-to-1 character replacements so character indices stay exact."""
    out = text
    for src, dst in _CHAR_NORM_MAP.items():
        out = out.replace(src, dst)
    return out


# Pattern format: (compiled_regex, category, rule_group, base_reason, suggestion_key)
_RULE_DEFINITIONS: list[tuple[re.Pattern[str], str, str, str, str]] = [
    # --- 1. Unquantified multi-word expressions (checked before single words) ---
    (
        re.compile(
            r"\b(multiple users|large amount|high performance|minimum delay|minimal delay|"
            r"high availability|high throughput|low latency|high uptime|high volumes?|"
            r"heavy load|large number|small number|minimal overhead|minimal requirements?)\b",
            re.I,
        ),
        "Vague",
        "unquantified_expressions",
        "Unquantified multi-word performance, volume, or concurrency expression",
        "unquantified_expression",
    ),
    (
        re.compile(
            r"\b(multiple|several|many|numerous)\s+(?:concurrent\s+)?[a-z]+\b",
            re.I,
        ),
        "Vague",
        "unquantified_expressions",
        "Unquantified cardinality modifier lacking an explicit count or list",
        "unquantified_count",
    ),
    # --- 2. Vague single terms & temporal/scalar qualifiers ---
    (
        re.compile(
            r"\b(quickly|fast|rapidly|rapid|briskly|swiftly|promptly|shortly|gradually|snappy)\b",
            re.I,
        ),
        "Vague",
        "vague_terms",
        "Unquantified speed or latency term without an explicit numeric threshold",
        "vague_speed",
    ),
    (
        re.compile(
            r"\b(efficiently|efficient|economically|easily|normally|adequately|adequate|sufficient|sufficiently|minimal|modest|lean|negligible|considerable|substantial)\b",
            re.I,
        ),
        "Vague",
        "vague_terms",
        "Unquantified operational, efficiency, or resource-usage qualifier",
        "vague_qualifier",
    ),
    (
        re.compile(
            r"\b(acceptable time|timely manner|reasonable (?:time|timeframe|duration|value|level)|"
            r"frequently|regularly|periodically|often|almost immediately|almost instantaneously)\b",
            re.I,
        ),
        "Vague",
        "vague_terms",
        "Unbounded time window, latency, or recurrence interval",
        "vague_timing",
    ),
    # --- 3. Subjective terms ---
    (
        re.compile(
            r"\b(user[- ]friendly|intuitive|user[- ]intuitive|self[- ]explanatory|naturally understandable)\b",
            re.I,
        ),
        "Subjective",
        "subjective_terms",
        "Usability claim relying on personal judgment instead of measurable task criteria",
        "subjective_usability",
    ),
    (
        re.compile(
            r"\b(attractive|appealing|eye[- ]catching|visually (?:balanced|impressive|compelling)|"
            r"sleek|stylish|modern|clean|neat|polished|refined|tasteful|elegant|executive[- ]ready|"
            r"uncluttered|vibrant|festive|professional appearance|appear professional)\b",
            re.I,
        ),
        "Subjective",
        "subjective_terms",
        "Aesthetic or visual presentation judgment lacking objective acceptance criteria",
        "subjective_aesthetic",
    ),
    (
        re.compile(
            r"\b(good|simple|convenient|easy to (?:use|learn|read|locate|navigate|upgrade|migrate|carry|spot|notice|scan|interpret)|"
            r"easier access|effortless(?:ly)?|hassle[- ]free|frustration[- ]free|stress[- ]free|"
            r"pleasant|pleasing|enjoy(?:able)?|comfortable|comforting|reassuring|empathetic|"
            r"warm|friendly|polite|welcoming|respectful|dignified|trustworthy|seamless(?:ly)?|common[- ]sense|straightforward|familiar)\b",
            re.I,
        ),
        "Subjective",
        "subjective_terms",
        "Subjective quality, simplicity, convenience, or tone descriptor",
        "subjective_quality",
    ),
    # --- 4. Unclear conditions / incomplete specifications ---
    (
        re.compile(
            r"\b(when required|if necessary|if needed|under suitable (?:[a-z]+\s+){0,2}conditions?|"
            r"where possible|where applicable|where permitted|as appropriate|as needed|as required)\b",
            re.I,
        ),
        "Incomplete",
        "unclear_conditions",
        "Open-ended conditional clause omitting concrete trigger conditions",
        "unclear_condition",
    ),
    (
        re.compile(r"\b(etc\.?|and so on|among others)\b", re.I),
        "Incomplete",
        "unclear_conditions",
        "Open-ended enumeration leaving required items/scope unbounded",
        "open_enumeration",
    ),
    (
        re.compile(r"\b(tbd|to be determined)\b|\[[^\]]+\]|\bxxx\b", re.I),
        "Incomplete",
        "unclear_conditions",
        "Unresolved specification placeholder or deferred detail",
        "unresolved_placeholder",
    ),
    (
        re.compile(
            r"\b(appropriate (?:[a-z]+\s+){0,2}(?:level|tier|team|unit|target|data|results?|alerts?|"
            r"penalties|fees|guidelines|nomenclature|organizations?|approvers?|cab|controller|action)|"
            r"various (?:parameters|email servers)|certain (?:point of time|transaction categories|criteria|privacy protocols)|"
            r"pre[- ]defined (?:amount|minimums?)|preset (?:limits?|minimums?|guardrails?)|grace period|operating bounds)\b",
            re.I,
        ),
        "Incomplete",
        "unclear_conditions",
        "Missing policy boundary, threshold value, or target role",
        "missing_policy",
    ),
    (
        re.compile(
            r"\b(depending on|until [a-z\s]+(?:stabilizes|responds|clears|succeeds)|"
            r"upon reconnection|prior to permanent (?:purging|deletion))\b",
            re.I,
        ),
        "Incomplete",
        "unclear_conditions",
        "Underspecified boundary condition, timeout, or fallback policy",
        "missing_policy",
    ),
    # --- 5. Bare security claims without named protocols/standards ---
    (
        re.compile(r"\b(secure|securely)\b", re.I),
        "Vague",
        "underspecified_security",
        "Unquantified security claim lacking threat model, auth protocol, or encryption standard",
        "underspecified_security",
    ),
]

_QUANTIFIED_REGEXES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b\d+(?:[.,]\d+)?\s*(?:%|(?:percent|ms|milliseconds?|seconds?|sec|minutes?|min|hours?|hrs?|days?|months?|years?|"
            r"mb|gb|kb|tb|bps|kbps|mbps|gbps|hz|khz|mhz|ghz|ppm|dpi|px|qps|rps|km/h|mm/s|kpa|dba|lux|liters?|l/h|mah|"
            r"concurrent\s+users|users|requests|connections|sessions|retries|attempts|clicks)\b)",
            re.I,
        ),
        "Measurable numeric constraint with explicit unit",
    ),
    (
        re.compile(
            r"\b(?:ISO\s*\d+|WCAG\s*\d+(?:\.\d+)?|AES-\d+(?:-[A-Z]+)?|TLS\s*\d+\.\d+|"
            r"OAuth\s*\d+(?:\.\d+)?|OIDC|SAML\s*\d+(?:\.\d+)?|FIDO2|HTTPS|mTLS|"
            r"HL7|FHIR|RFC\s*\d+|HIPAA|GDPR|FIPS\s*\d+-\d+|HTTP\s*\d{3}|ECDSA|Ed25519|SHA-256|CRC-32|bcrypt)\b",
            re.I,
        ),
        "Concrete named technical or security standard",
    ),
]

_SECURITY_MECHANISM_RE = re.compile(
    r"\b(aes|tls|ssl|oauth|oidc|saml|fido2|https|mtls|sha-?256|rsa|ecdsa|ed25519|"
    r"iso\s*27001|nist|fips|rbac|mfa|2fa|two-factor|encrypt|encrypted|encryption|"
    r"token|certificate|x\.509|hmac|bcrypt|argon2)\b",
    re.I,
)


@dataclass
class RuleFinding:
    """Single rule-based ambiguity finding with exact character offsets."""

    category: str
    rule_group: str
    matched_text: str
    start_char: int
    end_char: int
    severity: str  # "high" | "low"
    reason: str
    suggestion_key: str
    context_mitigated: bool = False
    context_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "rule_group": self.rule_group,
            "matched_text": self.matched_text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "severity": self.severity,
            "reason": self.reason,
            "suggestion_key": self.suggestion_key,
            "context_mitigated": self.context_mitigated,
            "context_note": self.context_note,
        }


@dataclass
class QuantifiedEvidence:
    """Measurable numeric or standard reference found in text."""

    matched_text: str
    start_char: int
    end_char: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_text": self.matched_text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "reason": self.reason,
        }


@dataclass
class RuleAnalysisResult:
    """Complete rule-engine output kept separate from ML predictions."""

    findings: list[RuleFinding] = field(default_factory=list)
    detected_issues: dict[str, list[RuleFinding]] = field(default_factory=dict)
    quantified_evidence: list[QuantifiedEvidence] = field(default_factory=list)
    pos_adverb_modifiers: list[str] = field(default_factory=list)

    @property
    def issue_classes(self) -> list[str]:
        """Ordered list of ambiguity classes flagged by rules."""
        return [
            cls
            for cls in ("Incomplete", "Subjective", "Vague")
            if self.detected_issues.get(cls)
        ]

    def secondary_issues(self, primary_label: str) -> list[dict[str, Any]]:
        """Return findings in categories other than the primary ML label."""
        return [
            f.to_dict() for f in self.findings if f.category != primary_label
        ]


def _overlapping_tokens(doc: Any, start: int, end: int) -> list[Any]:
    return [tok for tok in doc if tok.idx < end and (tok.idx + len(tok.text)) > start]


def _sentence_for_span(doc: Any, start: int, end: int) -> Any | None:
    for sent in doc.sents:
        if sent.start_char <= start and end <= sent.end_char:
            return sent
    return None


def _sentence_has_nummod_unit(sent: Any) -> bool:
    if sent is None:
        return False
    for tok in sent:
        if tok.pos_ == "NUM" and tok.dep_ in {"nummod", "appos", "pobj", "attr"}:
            return True
    return False


def analyze_rules(text: str) -> RuleAnalysisResult:
    """Inspect a requirement using regex + spaCy POS/dependency context."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    norm = _normalize_preserve_offsets(text)
    if not norm.strip():
        return RuleAnalysisResult()

    nlp = get_spacy_nlp()
    doc = nlp(norm)

    # 1. Extract quantified evidence & spaCy nummod evidence with offsets
    quantified: list[QuantifiedEvidence] = []
    seen_q_spans: set[tuple[int, int]] = set()
    for pattern, reason in _QUANTIFIED_REGEXES:
        for m in pattern.finditer(norm):
            span_key = (m.start(), m.end())
            if span_key not in seen_q_spans:
                seen_q_spans.add(span_key)
                quantified.append(
                    QuantifiedEvidence(
                        matched_text=text[m.start() : m.end()],
                        start_char=m.start(),
                        end_char=m.end(),
                        reason=reason,
                    )
                )

    # 2. Match ambiguity rules with overlap suppression & spaCy context checks
    occupied_ranges: list[tuple[int, int]] = []
    findings: list[RuleFinding] = []

    for pattern, category, rule_group, reason, sug_key in _RULE_DEFINITIONS:
        for m in pattern.finditer(norm):
            s, e = m.start(), m.end()
            # Suppress shorter matches nested inside an already matched multi-word span
            if any(os <= s and e <= oe for os, oe in occupied_ranges):
                continue

            span_tokens = _overlapping_tokens(doc, s, e)
            sent = _sentence_for_span(doc, s, e)
            sent_text = sent.text if sent is not None else norm

            # Context check A: Skip proper nouns (e.g., "Simple Mail Transfer Protocol")
            if span_tokens and all(tok.pos_ == "PROPN" for tok in span_tokens):
                continue

            # Context check B: Only flag "good" when used as adjective (skip noun uses)
            if m.group(0).lower() == "good" and span_tokens:
                if not any(tok.pos_ == "ADJ" for tok in span_tokens):
                    continue

            # Context check C: Skip "secure" when concrete security mechanism/standard is specified
            if rule_group == "underspecified_security" and _SECURITY_MECHANISM_RE.search(sent_text):
                continue

            # Context check D: Skip "multiple/several X" if sentence explicitly enumerates >=2 items or has nummod
            if sug_key == "unquantified_count":
                if re.search(r"(?:such as|including|:)\s+[^.]+,\s*[^.]+", sent_text, re.I):
                    continue
                if any(
                    tok.pos_ == "NUM" and tok.dep_ == "nummod"
                    for tok in (sent if sent is not None else doc)
                ):
                    continue

            # Context check E: Reduce severity when sentence already provides measurable numeric constraints
            sent_quant = [
                q
                for q in quantified
                if sent is None or (sent.start_char <= q.start_char and q.end_char <= sent.end_char)
            ]
            has_numeric_context = bool(sent_quant) or _sentence_has_nummod_unit(sent)

            severity = "high"
            context_mitigated = False
            context_note = ""

            if has_numeric_context and category in {"Vague", "Subjective"}:
                severity = "low"
                context_mitigated = True
                evidence_preview = ", ".join(q.matched_text for q in sent_quant[:3])
                if evidence_preview:
                    context_note = (
                        f"Co-occurs with measurable constraint(s) ({evidence_preview}); "
                        "flagged with reduced severity as stylistic redundancy."
                    )
                else:
                    context_note = (
                        "Co-occurs with a quantified numeric modifier in the same sentence; "
                        "flagged with reduced severity."
                    )

            occupied_ranges.append((s, e))
            findings.append(
                RuleFinding(
                    category=category,
                    rule_group=rule_group,
                    matched_text=text[s:e],
                    start_char=s,
                    end_char=e,
                    severity=severity,
                    reason=reason,
                    suggestion_key=sug_key,
                    context_mitigated=context_mitigated,
                    context_note=context_note,
                )
            )

    findings.sort(key=lambda f: f.start_char)
    grouped: dict[str, list[RuleFinding]] = {}
    for f in findings:
        grouped.setdefault(f.category, []).append(f)

    pos_adverbs = [
        tok.text
        for tok in doc
        if tok.pos_ == "ADV"
        and tok.text.lower().endswith("ly")
        and tok.text.lower()
        not in {
            "only",
            "daily",
            "monthly",
            "yearly",
            "automatically",
            "immediately",
            "strictly",
            "atomically",
            "cryptographically",
            "digitally",
            "simultaneously",
            "concurrently",
        }
    ]

    return RuleAnalysisResult(
        findings=findings,
        detected_issues=grouped,
        quantified_evidence=quantified,
        pos_adverb_modifiers=pos_adverbs,
    )
