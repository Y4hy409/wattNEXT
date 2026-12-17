"""Cross-cutting deterministic electrical safety overlay.

Runs before ML classification so urgent electrical hazards never wait
for low-confidence model triage.
"""

from __future__ import annotations

import re
from shared.contracts import SafetyOverlayResult

_SAFETY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("fire / smoke", re.compile(r"\b(fire|burning|burnt pole|smoke|nia|aag|jalu)\b", re.IGNORECASE)),
    ("sparking / short circuit", re.compile(r"\b(spark|sparking|short\s*circuit|blast|explosion|phatila)\b", re.IGNORECASE)),
    ("snapped / fallen live wire", re.compile(r"\b(snapped|live\s*wire|wire\s*fallen|hanging\s*wire|broken\s*conductor|tar\s*chhidi|tar\s*padi)\b", re.IGNORECASE)),
    ("electric shock / accident", re.compile(r"\b(shock|electrocution|electrocuted|accident|current\s*lagila|injury)\b", re.IGNORECASE)),
    ("hospital / critical facility", re.compile(r"\b(hospital|icu|medical\s*college|ambulance|oxygen)\b", re.IGNORECASE)),
]

_ODIA_UNICODE_TERMS: list[tuple[str, str]] = [
    ("fire / smoke (Odia)", "ନିଆଁ"),
    ("electric shock (Odia)", "ସକ୍"),
    ("snapped wire (Odia)", "ତାର ଛିଣ୍ଡି"),
    ("hospital emergency (Odia)", "ହସ୍ପିଟାଲ"),
]


def evaluate_safety_overlay(text: str | None) -> SafetyOverlayResult:
    """Detect urgent electrical hazard clues in English, Romanized Odia, or Odia text."""
    if not text or not text.strip():
        return SafetyOverlayResult(safety_flag=False)

    matched: list[str] = []
    reasons: list[str] = []

    for label, pattern in _SAFETY_PATTERNS:
        m = pattern.search(text)
        if m:
            matched.append(m.group(0))
            reasons.append(label)

    for label, term in _ODIA_UNICODE_TERMS:
        if term in text:
            matched.append(term)
            reasons.append(label)

    if not matched:
        return SafetyOverlayResult(safety_flag=False)

    return SafetyOverlayResult(
        safety_flag=True,
        safety_reason=f"Potential electrical safety hazard detected ({', '.join(reasons)})",
        matched_keywords=matched,
        recommended_action="Immediate safety dispatch verification by authorised Section Officer; do not wait for ML queue.",
    )
