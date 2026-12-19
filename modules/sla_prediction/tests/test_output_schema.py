"""Tests for FastAPI `predict_sla` integration contract and output schema validation."""

from __future__ import annotations

from datetime import datetime, timezone

from shared.contracts import SlaPredictionInput, SlaPredictionOutput
from modules.sla_prediction.inference import predict_sla


def test_predict_sla_conforms_to_shared_contract() -> None:
    payload = SlaPredictionInput(
        category="No Power Supply-Individual",
        sub_category="No Power Supply-Individual",
        segment_rural_urban="URBAN",
        jurisdiction={
            "circle": "Electrical Circle,Cuttack",
            "division": "CDD-1,CUTTACK",
            "subdivision": "SUB DIVISION 06",
            "section": "BIDANASI",
        },
        received_at=datetime(2026, 2, 1, 10, 30, tzinfo=timezone.utc),
        available_features={"source_channel": "Call Centre", "consumer_category": "DOM_OTH"},
    )
    raw = predict_sla(payload.model_dump())
    validated = SlaPredictionOutput.model_validate(raw)
    assert validated.sla_breach_risk in {"low", "medium", "high", "unknown"}
    if not validated.is_stub:
        assert validated.estimated_resolution_hours is not None
        assert validated.sla_deadline is not None
        assert validated.risk_probability is not None
        assert 0.0 <= validated.risk_probability <= 1.0


def test_predict_sla_handles_missing_category_safely() -> None:
    payload = SlaPredictionInput(
        category=None,
        sub_category=None,
        segment_rural_urban="RURAL",
        jurisdiction={"section": "CHOUDWAR"},
        received_at=datetime(2026, 2, 1, 10, 30, tzinfo=timezone.utc),
        available_features={"source_channel": "IVRS"},
    )
    raw = predict_sla(payload.model_dump())
    validated = SlaPredictionOutput.model_validate(raw)
    assert validated.sla_deadline is None
    assert validated.sla_breach_risk == "unknown"
    assert validated.needs_human_review is True

