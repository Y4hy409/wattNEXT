"""Shared Pydantic v2 contracts between WattNEXT Full-Stack Integration (Yahya)
and the independent ML/NLP/Location/STT modules.

Matches the interface contracts defined in `doc/task.md`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


LanguageHint = Literal["odia", "english", "mixed", "romanized_odia", "unknown"]
IntakeMode = Literal["web_form", "helpline_live", "voice_upload", "ivr_transfer", "structured_import"]
RiskLevel = Literal["low", "medium", "high", "unknown"]
ConfidenceTier = Literal["low", "medium", "high"]
ActorRole = Literal["consumer", "operator", "officer", "system"]


# --- Module 1: Complaint Classification (Owner: Kavi Priya J) ---

class ClassificationInput(BaseModel):
    complaint_text: str = ""
    language_hint: LanguageHint = "unknown"
    structured_features: dict[str, Any] = Field(default_factory=dict)


class ClassificationAlternative(BaseModel):
    category: str
    sub_category: str | None = None
    confidence: float


class ClassificationOutput(BaseModel):
    category: str | None = None
    sub_category: str | None = None
    confidence: float = 0.0
    alternatives: list[ClassificationAlternative] = Field(default_factory=list)
    needs_human_review: bool = True
    model_version: str = "stub-integration-v1"
    is_stub: bool = False


# --- Module 2: Location & Jurisdiction (Owner: Noel Joshua F) ---

class Jurisdiction(BaseModel):
    discom: str | None = None
    circle: str | None = None
    division: str | None = None
    subdivision: str | None = None
    section: str | None = None


class LocationCandidate(BaseModel):
    matched_place_id: str | None = None
    matched_place_name: str
    jurisdiction: Jurisdiction
    match_score: float


class LocationInput(BaseModel):
    complaint_text: str = ""
    location_phrase: str | None = None
    reported_circle: str | None = None
    reported_division: str | None = None
    reported_sub_division: str | None = None
    reported_section: str | None = None


class LocationOutput(BaseModel):
    extracted_location: str | None = None
    matched_place_id: str | None = None
    matched_place_name: str | None = None
    jurisdiction: Jurisdiction = Field(default_factory=Jurisdiction)
    match_score: float = 0.0
    candidate_matches: list[LocationCandidate] = Field(default_factory=list)
    needs_human_review: bool = True
    reference_version: str = "stub-integration-v1"
    is_stub: bool = False


# --- Module 3: SLA & Resolution-Time Prediction (Owner: Kameshwar S) ---

class SlaPredictionInput(BaseModel):
    category: str | None = None
    sub_category: str | None = None
    segment_rural_urban: str = "URBAN"
    jurisdiction: dict[str, Any] = Field(default_factory=dict)
    received_at: datetime
    available_features: dict[str, Any] = Field(default_factory=dict)


class SlaPredictionOutput(BaseModel):
    estimated_resolution_hours: float | None = None
    sla_deadline: datetime | None = None
    sla_breach_risk: RiskLevel = "unknown"
    risk_probability: float | None = None
    confidence: ConfidenceTier = "low"
    rule_reference: str | None = None
    needs_human_review: bool = True
    model_version: str = "stub-integration-v1"
    is_stub: bool = False


# --- Shared Upstream STT Adapter (App integration: Yahya, Model eval: Kavi) ---

class SttTranscriptOutput(BaseModel):
    raw_transcript: str
    language_detected: LanguageHint = "unknown"
    confidence: float = 0.0
    model_candidate: str = "sravaani-0.5-live-adapter"
    needs_operator_correction: bool = True
    audio_sample_rate_hz: int | None = None
    error: str | None = None
    is_stub: bool = False


# --- Full-Stack Orchestration Contracts (Owner: Mohammed Yahya S) ---

class SafetyOverlayResult(BaseModel):
    safety_flag: bool = False
    safety_reason: str | None = None
    matched_keywords: list[str] = Field(default_factory=list)
    recommended_action: str | None = None


class ComplaintIntakeRequest(BaseModel):
    source_channel: str = "Web Portal"
    intake_mode: IntakeMode = "web_form"
    attending_agent_id: str | None = None
    capturing_user_id: str | None = None
    consumer_category: str = "DOM_OTH"
    segment_rural_urban: Literal["RURAL", "URBAN"] = "URBAN"
    raw_narrative: str | None = None
    corrected_narrative: str | None = None
    language_hint: LanguageHint = "unknown"
    reported_location_text: str | None = None
    reported_circle: str | None = None
    reported_division: str | None = None
    reported_sub_division: str | None = None
    reported_section: str | None = None
    stt_used: bool = False
    stt_model_version: str | None = None
    stt_confidence: float | None = None
    received_at: datetime | None = None


class TranscriptCorrectionRequest(BaseModel):
    corrected_narrative: str
    operator_id: str
    reason: str | None = "Operator verified / corrected transcript"


class OfficerOverrideRequest(BaseModel):
    actor_id: str
    actor_role: ActorRole = "operator"
    final_complaint_type: str | None = None
    final_complaint_sub_type: str | None = None
    assigned_office: str | None = None
    assigned_officer_id: str | None = None
    current_status: str | None = None
    final_jurisdiction: Jurisdiction | None = None
    reason: str = "Manual operator/officer review"
