"""Failure taxonomy and exact label parsing.

Labels are parsed exactly: the output must contain one line of the form
``label: <value>`` and nothing else on that line. Substring matching would
let "not billing, label: account" pass a billing check, so it is not used.
Parsed and expected labels are case-normalised before comparison.

The taxonomy only lists failure types this code can actually return.
Deterministic checks cannot detect hallucination, so there is no
hallucination category here; that needs sampled human review.
"""

import re
from typing import Any

FAILURES: tuple[str, ...] = (
    "format",
    "missing_info",
    "refusal",
    "too_verbose",
    "wrong_label",
)

_LABEL_LINE = re.compile(r"^\s*label:\s*([A-Za-z0-9][A-Za-z0-9_-]*)\s*$", re.IGNORECASE)
MAX_CONCISE_WORDS = 80


def normalise_label(label: str | None) -> str:
    return (label or "").strip().lower()


def parse_label(output: str) -> str | None:
    """Return the single exact ``label: <value>`` value, normalised.

    Returns None when there is no such line, or when there are several
    (ambiguous output should fail format checks, not pick a winner).
    """
    matches = [
        match.group(1)
        for line in output.splitlines()
        if (match := _LABEL_LINE.match(line))
    ]
    if len(matches) != 1:
        return None
    return normalise_label(matches[0])


def classify_failure(
    task: dict[str, Any], output: str, passed: bool
) -> str | None:
    if passed:
        return None
    text = output.lower()
    if "cannot help" in text or "can't help" in text:
        return "refusal"
    if len(output.split()) > MAX_CONCISE_WORDS:
        return "too_verbose"
    parsed = parse_label(output)
    if parsed is None:
        return "format"
    expected = normalise_label(task.get("expected_label"))
    if expected and parsed != expected:
        return "wrong_label"
    return "missing_info"
