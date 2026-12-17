"""End-to-end integration tests for Yahya's FastAPI workflow."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.db import db
from backend.app.main import app


@pytest.fixture()
def client(tmp_path: Path):
    db.sqlite_path = str(tmp_path / "test_wattnext.db")
    db.database_url = ""
    db.uses_postgres = False
    db.init_and_seed()
    with TestClient(app) as c:
        yield c


def test_health_and_reference_endpoints(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["reference_counts"]["jurisdictions"] >= 1
    assert body["reference_counts"]["sla_rules"] >= 1


def test_safety_overlay_and_immutable_audit_trail(client: TestClient) -> None:
    create_res = client.post(
        "/api/complaints",
        json={
            "source_channel": "Fuse Call Centre",
            "intake_mode": "helpline_live",
            "attending_agent_id": "OP-101",
            "capturing_user_id": "OP-101",
            "consumer_category": "DOM_OTH",
            "segment_rural_urban": "URBAN",
            "raw_narrative": "Live electric wire snapped near Bidanasi school",
            "language_hint": "english",
            "reported_section": "BIDANASI",
        },
    )
    assert create_res.status_code == 201
    detail = create_res.json()
    cid = detail["complaint"]["complaint_id"]

    assert detail["complaint"]["safety_flag"] is True
    assert detail["complaint"]["current_status"] == "URGENT_SAFETY_REVIEW"
    assert detail["complaint"]["final_complaint_type"] == "Emergency"
    assert detail["complaint"]["final_jurisdiction_json"]["section"] == "BIDANASI"
    assert len(detail["audit_log"]) == 1

    # Operator corrects transcript — original raw_narrative remains immutable.
    tx_res = client.patch(
        f"/api/complaints/{cid}/transcript",
        json={
            "corrected_narrative": "Live electric wire snapped near Bidanasi High School gate",
            "operator_id": "OP-101",
        },
    )
    assert tx_res.status_code == 200
    tx_detail = tx_res.json()
    assert tx_detail["complaint"]["raw_narrative"] == "Live electric wire snapped near Bidanasi school"
    assert tx_detail["complaint"]["corrected_narrative"] == "Live electric wire snapped near Bidanasi High School gate"
    assert len(tx_detail["audit_log"]) == 2

    # Officer assigns and overrides status.
    rev_res = client.patch(
        f"/api/complaints/{cid}/review",
        json={
            "actor_id": "OFF-22",
            "actor_role": "officer",
            "assigned_office": "Section Office",
            "assigned_officer_id": "JE-BIDANASI-1",
            "current_status": "ASSIGNED",
            "reason": "Dispatched line crew immediately",
        },
    )
    assert rev_res.status_code == 200
    rev_detail = rev_res.json()
    assert rev_detail["complaint"]["current_status"] == "ASSIGNED"
    assert len(rev_detail["audit_log"]) == 3


def test_structured_intake_without_narrative_and_stt_stub(client: TestClient) -> None:
    res = client.post(
        "/api/complaints",
        json={
            "source_channel": "IVRS",
            "intake_mode": "structured_import",
            "consumer_category": "DOM_OTH",
            "segment_rural_urban": "RURAL",
            "reported_section": "CHOUDWAR",
        },
    )
    assert res.status_code == 201
    detail = res.json()
    assert detail["complaint"]["safety_flag"] is False
    assert detail["complaint"]["final_jurisdiction_json"]["division"] == "CED,CUTTACK"

    stt_res = client.post(
        "/api/stt/transcribe",
        files={"file": ("sample.wav", b"RIFF0000WAVE", "audio/wav")},
        data={"language_hint": "odia"},
    )
    assert stt_res.status_code == 200
    assert stt_res.json()["needs_operator_correction"] is True
