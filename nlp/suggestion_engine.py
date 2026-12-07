"""Template-based (non-generative) rewrite suggestion engine.

Generates structured, placeholder-driven rewrite examples for rule findings and
ML-predicted ambiguity classes. Every suggestion explicitly marks itself as an
example needing human/stakeholder validation and lists its underlying assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nlp.ambiguity_rules import RuleFinding


_EXAMPLE_LABEL = "Example Rewrite Template (Needs Human Validation)"
_VALIDATION_NOTE = (
    "This template is an illustrative rewrite pattern, not an authoritative specification. "
    "Stakeholders and engineers must validate and replace every bracketed placeholder."
)


@dataclass
class RewriteSuggestion:
    """Structured template suggestion with explicit assumptions."""

    issue_category: str
    trigger_text: str
    label: str
    template: str
    assumptions: list[str] = field(default_factory=list)
    validation_note: str = _VALIDATION_NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_category": self.issue_category,
            "trigger_text": self.trigger_text,
            "label": self.label,
            "template": self.template,
            "assumptions": self.assumptions,
            "validation_note": self.validation_note,
        }


_SUGGESTION_TEMPLATES: dict[str, dict[str, Any]] = {
    "vague_speed": {
        "template": (
            "The [system/component] shall complete [action/operation] within "
            "[X seconds / X ms] for [percentile, e.g. 95%] of requests under "
            "[N concurrent users] load."
        ),
        "assumptions": [
            "Assumes responsiveness is evaluated via response time at a target percentile rather than an average.",
            "Assumes [X seconds / X ms], [percentile], and [N concurrent users] will be supplied by performance engineering.",
        ],
    },
    "vague_qualifier": {
        "template": (
            "The [system/component] shall [perform operation] while maintaining "
            "[metric name, e.g. CPU <= X%, RAM <= Y MB, error rate <= Z%] under "
            "[defined workload]."
        ),
        "assumptions": [
            "Assumes the quality attribute can be operationalized using resource utilization or throughput telemetry.",
            "Assumes baseline workload [defined workload] and threshold values will be verified with system architects.",
        ],
    },
    "vague_timing": {
        "template": (
            "The [system/component] shall [trigger/execute task] every "
            "[interval, e.g. X minutes] (or within [X seconds] of [trigger event])."
        ),
        "assumptions": [
            "Assumes either a fixed periodic schedule or an event-driven SLA bound is applicable.",
            "Assumes exact timing parameters [interval] and [trigger event] will be confirmed by domain owners.",
        ],
    },
    "unquantified_expression": {
        "template": (
            "The [system/component] shall support up to [N users / M MB volume] "
            "with maximum latency of [X ms] at [percentile, e.g. 99%] and minimum "
            "availability of [P%, e.g. 99.9%]."
        ),
        "assumptions": [
            "Assumes capacity, latency, and uptime targets can be specified independently using measurable bounds.",
            "Assumes [N users], [M MB volume], [X ms], and [P%] reflect agreed SLAs rather than estimates.",
        ],
    },
    "unquantified_count": {
        "template": (
            "The [system/component] shall support at least [N items/types], "
            "specifically: [Item A], [Item B], and [Item C] (or up to [Max N] "
            "simultaneous [entities])."
        ),
        "assumptions": [
            "Assumes an explicit count [N] or closed enumeration can replace the open quantifier.",
            "Assumes stakeholders will confirm whether [N] is a minimum floor or maximum cap.",
        ],
    },
    "subjective_usability": {
        "template": (
            "At least [P%, e.g. 90%] of [target user role] participants shall "
            "complete [specific core task] within [X minutes] and [<= K errors] "
            "during usability testing without external assistance."
        ),
        "assumptions": [
            "Assumes perceived ease-of-use can be validated through task-completion rate and time-on-task metrics.",
            "Assumes [target user role], [specific core task], [P%], and [X minutes] will be agreed with UX/product leads.",
        ],
    },
    "subjective_aesthetic": {
        "template": (
            "The [interface/screen] shall conform to [named design system / "
            "brand style guide version] and satisfy [WCAG 2.1 Level AA] contrast "
            "ratio >= [4.5:1] across all [UI components]."
        ),
        "assumptions": [
            "Assumes visual expectations can be anchored to a concrete style guide and accessibility standard.",
            "Assumes the referenced design standard exists and will be linked prior to implementation.",
        ],
    },
    "subjective_quality": {
        "template": (
            "The [feature/workflow] shall enable [target role] to complete [task] "
            "in at most [K steps/clicks] and adhere to [documented guideline or "
            "objective acceptance test]."
        ),
        "assumptions": [
            "Assumes subjective satisfaction correlates with bounded interaction steps or documented style rules.",
            "Assumes [K steps/clicks] and [documented guideline] will be reviewed by product stakeholders.",
        ],
    },
    "unclear_condition": {
        "template": (
            "When [explicit trigger condition, e.g. metric > threshold X for Y seconds], "
            "the [system/actor] shall [deterministic action] within [X seconds]; "
            "otherwise, [fallback behavior]."
        ),
        "assumptions": [
            "Assumes an unambiguous boolean or numeric trigger condition exists to replace the open clause.",
            "Assumes both normal trigger behavior and fallback behavior will be confirmed by domain experts.",
        ],
    },
    "open_enumeration": {
        "template": (
            "The [system/component] shall support the following complete list of "
            "[items/formats/fields]: [Item 1], [Item 2], and [Item 3]."
        ),
        "assumptions": [
            "Assumes a closed, finite scope is required for Version [V] testing and implementation.",
            "Assumes stakeholders will verify that no required items were omitted from the closed list.",
        ],
    },
    "unresolved_placeholder": {
        "template": (
            "Replace placeholder '[trigger_text]' with the concrete value, rule, "
            "or target identifier approved in [Specification Document / Section #]."
        ),
        "assumptions": [
            "Assumes the missing specification value has not yet been finalized in upstream documentation.",
            "Assumes engineering sign-off will be blocked until the placeholder is resolved.",
        ],
    },
    "missing_policy": {
        "template": (
            "The [authorized role / system] shall [action] when [exact threshold / "
            "timeout = X units] is reached, retaining records for [retention period] "
            "and logging [audit fields] on [success/failure]."
        ),
        "assumptions": [
            "Assumes an explicit numerical threshold, role permission, or retention policy governs this rule.",
            "Assumes legal, security, or business owners will supply the exact policy constants.",
        ],
    },
    "underspecified_security": {
        "template": (
            "The [system/endpoint] shall enforce [authentication, e.g. OAuth 2.0 / MFA], "
            "encrypt data in transit with [TLS 1.3] and at rest with [AES-256-GCM], "
            "and restrict access to [explicit roles] per [compliance standard]."
        ),
        "assumptions": [
            "Assumes security requirements must name concrete authentication, encryption, and authorization controls.",
            "Assumes specific cryptographic suites and compliance standards will be approved by InfoSec.",
        ],
    },
}

_CLASS_FALLBACK_KEY: dict[str, str] = {
    "Vague": "unquantified_expression",
    "Subjective": "subjective_quality",
    "Incomplete": "missing_policy",
}


def generate_suggestions(
    findings: list[RuleFinding],
    predicted_class: str | None = None,
) -> list[dict[str, Any]]:
    """Produce deduplicated template-based suggestions from rule findings and/or ML class."""
    suggestions: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for finding in findings:
        spec = _SUGGESTION_TEMPLATES.get(finding.suggestion_key)
        if spec is None:
            continue
        dedup_key = (finding.suggestion_key, finding.matched_text.lower())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        template_text = spec["template"].replace("[trigger_text]", finding.matched_text)
        suggestions.append(
            RewriteSuggestion(
                issue_category=finding.category,
                trigger_text=finding.matched_text,
                label=_EXAMPLE_LABEL,
                template=template_text,
                assumptions=list(spec["assumptions"]),
            ).to_dict()
        )

    # Provide a general class-level template if ML flagged ambiguity with no specific rule trigger
    if not suggestions and predicted_class in _CLASS_FALLBACK_KEY:
        fb_key = _CLASS_FALLBACK_KEY[predicted_class]
        spec = _SUGGESTION_TEMPLATES[fb_key]
        suggestions.append(
            RewriteSuggestion(
                issue_category=predicted_class,
                trigger_text=f"ML-predicted {predicted_class} (no explicit keyword trigger)",
                label=_EXAMPLE_LABEL,
                template=spec["template"],
                assumptions=list(spec["assumptions"])
                + [
                    "Assumes implicit phrasing in the requirement omits measurable criteria even without standard trigger keywords."
                ],
            ).to_dict()
        )

    return suggestions
