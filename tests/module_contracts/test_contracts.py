"""Contract verification tests for shared module schemas."""

from __future__ import annotations

from datetime import datetime, timezone

from shared.contracts import (
    ClassificationInput,
    ClassificationOutput,
    LocationInput,
    LocationOutput,
    SlaPredictionInput,
    SlaPredictionOutput,
    SttTranscriptOutput,
)


def test_classification_contract_roundtrip() -> None:
    inp = ClassificationInput(complaint_text="Low voltage in Badambadi", language_hint="english")
    out = ClassificationOutput(category="Supply Issues", confidence=0.85, needs_human_review=False)
    assert inp.language_hint == "english"
    assert out.category == "Supply Issues"
    assert 0.0 <= out.confidence <= 1.0


def test_location_contract_roundtrip() -> None:
    inp = LocationInput(complaint_text="Current nahi", location_phrase="Bidanasi")
    out = LocationOutput(extracted_location="Bidanasi", match_score=0.92, needs_human_review=False)
    assert inp.location_phrase == "Bidanasi"
    assert out.match_score == 0.92


def test_sla_contract_roundtrip() -> None:
    now = datetime.now(timezone.utc)
    inp = SlaPredictionInput(category="No Power Supply-Individual", segment_rural_urban="URBAN", received_at=now)
    out = SlaPredictionOutput(sla_deadline=now, sla_breach_risk="low", confidence="medium", needs_human_review=False)
    assert inp.segment_rural_urban == "URBAN"
    assert out.sla_breach_risk == "low"


def test_stt_contract_defaults() -> None:
    out = SttTranscriptOutput(raw_transcript="Aji current nahi", language_detected="romanized_odia", confidence=0.7)
    assert out.needs_operator_correction is True
