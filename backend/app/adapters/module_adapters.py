"""Pluggable adapters connecting Yahya's FastAPI backend to the 4 module slots.

If a teammate has implemented their module entry point under `modules/*`,
the adapter invokes it and validates its output against `shared/contracts.py`.
Otherwise, the adapter returns an explicit contract-compliant stub/advisory
response (`is_stub=True`, `needs_human_review=True`) without fabricating ML accuracy.
"""

from __future__ import annotations

import importlib
from datetime import timedelta
from typing import Any, Callable

from backend.app.db import Database
from backend.app.safety import evaluate_safety_overlay
from shared.contracts import (
    ClassificationInput,
    ClassificationOutput,
    Jurisdiction,
    LocationInput,
    LocationOutput,
    SlaPredictionInput,
    SlaPredictionOutput,
    SttTranscriptOutput,
)


def _try_load_callable(module_path: str, attr: str) -> Callable[..., Any] | None:
    try:
        mod = importlib.import_module(module_path)
        fn = getattr(mod, attr, None)
        return fn if callable(fn) else None
    except Exception:
        return None


def module_availability() -> dict[str, bool]:
    """Report which teammate modules are currently plugged in vs running on integration stubs."""
    return {
        "classification": _try_load_callable("modules.classification.inference", "predict_complaint") is not None,
        "location": _try_load_callable("modules.location.inference", "resolve_location") is not None,
        "sla_prediction": _try_load_callable("modules.sla_prediction.inference", "predict_sla") is not None,
        "stt": _try_load_callable("modules.stt.adapter", "transcribe_audio") is not None,
    }


def run_classification_adapter(payload: ClassificationInput) -> ClassificationOutput:
    """Invoke Kavi's classification module if present, else return honest integration stub."""
    fn = _try_load_callable("modules.classification.inference", "predict_complaint")
    if fn is not None:
        raw = fn(payload.model_dump())
        return ClassificationOutput.model_validate(raw)

    # Integration fallback: honour safety overlay deterministically; otherwise route to human review.
    safety = evaluate_safety_overlay(payload.complaint_text)
    if safety.safety_flag:
        return ClassificationOutput(
            category="Emergency",
            sub_category="Fire/Accident/Hospital Electricity Issue",
            confidence=0.95,
            alternatives=[],
            needs_human_review=True,
            model_version="safety-overlay-fallback-v1",
            is_stub=True,
        )

    return ClassificationOutput(
        category=None,
        sub_category=None,
        confidence=0.0,
        alternatives=[],
        needs_human_review=True,
        model_version="integration-stub-awaiting-kavi-module",
        is_stub=True,
    )


def run_location_adapter(payload: LocationInput, database: Database) -> LocationOutput:
    """Invoke Noel's location module if present, else match exact structured hierarchy in DB."""
    fn = _try_load_callable("modules.location.inference", "resolve_location")
    if fn is not None:
        raw = fn(payload.model_dump())
        return LocationOutput.model_validate(raw)

    ph = database._ph()
    if payload.reported_section:
        rows = database.fetch_all(
            f"""
            SELECT jurisdiction_id, discom, circle_name, division_name, sub_division_name, section_name, reference_version
            FROM jurisdiction_hierarchy
            WHERE LOWER(section_name) = LOWER({ph})
            """,
            (payload.reported_section.strip(),),
        )
        if len(rows) == 1:
            r = rows[0]
            return LocationOutput(
                extracted_location=payload.reported_section,
                matched_place_id=f"JUR-{r['jurisdiction_id']}",
                matched_place_name=r["section_name"],
                jurisdiction=Jurisdiction(
                    discom=r["discom"],
                    circle=r["circle_name"],
                    division=r["division_name"],
                    subdivision=r["sub_division_name"],
                    section=r["section_name"],
                ),
                match_score=1.0,
                candidate_matches=[],
                needs_human_review=False,
                reference_version=r["reference_version"],
                is_stub=True,
            )

    return LocationOutput(
        extracted_location=payload.location_phrase or payload.reported_section,
        matched_place_id=None,
        matched_place_name=None,
        jurisdiction=Jurisdiction(
            discom="TPCODL" if payload.reported_circle else None,
            circle=payload.reported_circle,
            division=payload.reported_division,
            subdivision=payload.reported_sub_division,
            section=payload.reported_section,
        ),
        match_score=0.0,
        candidate_matches=[],
        needs_human_review=True,
        reference_version="integration-stub-awaiting-noel-module",
        is_stub=True,
    )


def _lookup_authoritative_sla_rule(
    database: Database,
    category: str | None,
    sub_category: str | None,
    segment_rural_urban: str,
) -> dict[str, Any] | None:
    if not category:
        return None
    rules = database.fetch_all("SELECT * FROM sla_rules")
    seg = (segment_rural_urban or "URBAN").upper()

    # Prefer exact (complaint_type, complaint_sub_type, segment) match, then broader matches.
    candidates: list[tuple[int, dict[str, Any]]] = []
    for r in rules:
        if r["complaint_type"].lower() != category.lower():
            continue
        score = 1
        r_sub = r.get("complaint_sub_type")
        r_seg = r.get("segment_rural_urban")
        if r_sub and sub_category and r_sub.lower() == sub_category.lower():
            score += 4
        elif r_sub and sub_category and r_sub.lower() != sub_category.lower():
            continue
        if r_seg and r_seg.upper() == seg:
            score += 2
        elif r_seg and r_seg.upper() != seg:
            continue
        candidates.append((score, r))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def run_sla_adapter(payload: SlaPredictionInput, database: Database) -> SlaPredictionOutput:
    """Invoke Kamesh's SLA module if present, else compute official rule deadline only."""
    fn = _try_load_callable("modules.sla_prediction.inference", "predict_sla")
    if fn is not None:
        raw = fn(payload.model_dump())
        return SlaPredictionOutput.model_validate(raw)

    rule = _lookup_authoritative_sla_rule(
        database,
        payload.category,
        payload.sub_category,
        payload.segment_rural_urban,
    )
    if rule and rule.get("sla_hours") is not None:
        deadline = payload.received_at + timedelta(hours=float(rule["sla_hours"]))
        return SlaPredictionOutput(
            estimated_resolution_hours=None,
            sla_deadline=deadline,
            sla_breach_risk="high" if payload.category == "Emergency" else "unknown",
            risk_probability=None,
            confidence="low",
            rule_reference=rule["rule_reference"],
            needs_human_review=True,
            model_version="official-rule-lookup-awaiting-kamesh-module",
            is_stub=True,
        )

    return SlaPredictionOutput(
        estimated_resolution_hours=None,
        sla_deadline=None,
        sla_breach_risk="unknown",
        risk_probability=None,
        confidence="low",
        rule_reference=None,
        needs_human_review=True,
        model_version="integration-stub-awaiting-kamesh-module",
        is_stub=True,
    )


def run_stt_adapter(
    audio_bytes: bytes,
    filename: str,
    language_hint: str = "unknown",
) -> SttTranscriptOutput:
    """Invoke local STT adapter if configured, else return operator-transcription fallback."""
    fn = _try_load_callable("modules.stt.adapter", "transcribe_audio")
    if fn is not None:
        raw = fn(audio_bytes, filename, language_hint)
        return SttTranscriptOutput.model_validate(raw)

    return SttTranscriptOutput(
        raw_transcript="",
        language_detected=language_hint if language_hint in {"odia", "english", "mixed", "romanized_odia"} else "unknown",
        confidence=0.0,
        model_candidate="sravaani-0.5-live / shruti-odia (adapter-placeholder)",
        needs_operator_correction=True,
        error=(
            f"Received audio '{filename}' ({len(audio_bytes)} bytes). Local ASR weights are not installed "
            "in this integration environment; operator manual transcript entry is required."
        ),
        is_stub=True,
    )
