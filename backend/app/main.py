"""WattNEXT FastAPI integration server (Mohammed Yahya S — Team Lead)."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.app.adapters.module_adapters import (
    module_availability,
    run_classification_adapter,
    run_location_adapter,
    run_sla_adapter,
    run_stt_adapter,
)
from backend.app.config import ROOT_DIR, settings
from backend.app.db import db
from backend.app.safety import evaluate_safety_overlay
from shared.contracts import (
    ClassificationInput,
    ComplaintIntakeRequest,
    LocationInput,
    OfficerOverrideRequest,
    SlaPredictionInput,
    TranscriptCorrectionRequest,
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _generate_complaint_id() -> str:
    return f"WN-{_now_utc().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"


def _suggest_office(category: str | None) -> str:
    if category in {"Billing Matters", "Meter Reading"}:
        return "Billing Group"
    if category == "Meter Management":
        return "Meter Management Group"
    return "Section Office"


def _run_pipeline_and_store_prediction(
    complaint_id: str,
    narrative: str | None,
    language_hint: str,
    intake: dict[str, Any],
    received_at: datetime,
) -> dict[str, Any]:
    """Run safety overlay + pluggable module adapters and persist advisory predictions."""
    text = narrative or ""
    safety = evaluate_safety_overlay(text)

    cls_out = run_classification_adapter(
        ClassificationInput(
            complaint_text=text,
            language_hint=language_hint,
            structured_features={
                "source_channel": intake["source_channel"],
                "consumer_category": intake["consumer_category"],
                "segment_rural_urban": intake["segment_rural_urban"],
            },
        )
    )

    loc_out = run_location_adapter(
        LocationInput(
            complaint_text=text,
            location_phrase=intake.get("reported_location_text"),
            reported_circle=intake.get("reported_circle"),
            reported_division=intake.get("reported_division"),
            reported_sub_division=intake.get("reported_sub_division"),
            reported_section=intake.get("reported_section"),
        ),
        db,
    )

    effective_cat = "Emergency" if safety.safety_flag else cls_out.category
    effective_sub = "Fire/Accident/Hospital Electricity Issue" if safety.safety_flag else cls_out.sub_category

    sla_out = run_sla_adapter(
        SlaPredictionInput(
            category=effective_cat,
            sub_category=effective_sub,
            segment_rural_urban=intake["segment_rural_urban"],
            jurisdiction=loc_out.jurisdiction.model_dump(),
            received_at=received_at,
            available_features={"source_channel": intake["source_channel"], "safety_flag": safety.safety_flag},
        ),
        db,
    )

    ph = db._ph()
    db.execute(
        f"""
        INSERT INTO complaint_predictions (
            complaint_id, predicted_category, predicted_sub_category,
            classification_confidence, classification_alternatives, classification_needs_review,
            classification_model_version, extracted_location, matched_place_id, matched_place_name,
            predicted_jurisdiction, location_match_score, location_needs_review, location_reference_version,
            estimated_resolution_hours, sla_deadline, sla_breach_risk, risk_probability,
            sla_confidence, sla_rule_reference, sla_needs_review, sla_model_version, created_at
        ) VALUES (
            {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph},
            {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}
        )
        """,
        (
            complaint_id,
            cls_out.category,
            cls_out.sub_category,
            cls_out.confidence,
            json.dumps([a.model_dump() for a in cls_out.alternatives]),
            int(cls_out.needs_human_review) if not db.uses_postgres else cls_out.needs_human_review,
            cls_out.model_version,
            loc_out.extracted_location,
            loc_out.matched_place_id,
            loc_out.matched_place_name,
            json.dumps(loc_out.jurisdiction.model_dump()),
            loc_out.match_score,
            int(loc_out.needs_human_review) if not db.uses_postgres else loc_out.needs_human_review,
            loc_out.reference_version,
            sla_out.estimated_resolution_hours,
            sla_out.sla_deadline.isoformat() if sla_out.sla_deadline else None,
            sla_out.sla_breach_risk,
            sla_out.risk_probability,
            sla_out.confidence,
            sla_out.rule_reference,
            int(sla_out.needs_human_review) if not db.uses_postgres else sla_out.needs_human_review,
            sla_out.model_version,
            _now_utc().isoformat(),
        ),
    )

    return {
        "safety": safety.model_dump(),
        "classification": cls_out.model_dump(),
        "location": loc_out.model_dump(),
        "sla": sla_out.model_dump(),
        "effective_category": effective_cat,
        "effective_sub_category": effective_sub,
    }


def _parse_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return default


def _format_complaint_row(row: dict[str, Any]) -> dict[str, Any]:
    row["safety_flag"] = bool(row.get("safety_flag"))
    row["stt_used"] = bool(row.get("stt_used"))
    row["final_jurisdiction_json"] = _parse_json_field(row.get("final_jurisdiction_json"), {})
    return row


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_and_seed()
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    jur_count = db.fetch_one("SELECT COUNT(*) AS cnt FROM jurisdiction_hierarchy") or {"cnt": 0}
    rule_count = db.fetch_one("SELECT COUNT(*) AS cnt FROM sla_rules") or {"cnt": 0}
    return {
        "status": "ok",
        "version": settings.app_version,
        "database_backend": "postgresql" if db.uses_postgres else "sqlite",
        "reference_counts": {
            "jurisdictions": jur_count["cnt"],
            "sla_rules": rule_count["cnt"],
        },
        "modules_plugged_in": module_availability(),
    }


@app.get("/api/reference/jurisdictions")
def list_jurisdictions(search: str | None = None) -> dict[str, Any]:
    if search:
        ph = db._ph()
        q = f"%{search.strip()}%"
        rows = db.fetch_all(
            f"""
            SELECT * FROM jurisdiction_hierarchy
            WHERE LOWER(section_name) LIKE LOWER({ph})
               OR LOWER(division_name) LIKE LOWER({ph})
               OR LOWER(circle_name) LIKE LOWER({ph})
            ORDER BY circle_name, division_name, section_name
            LIMIT 100
            """,
            (q, q, q),
        )
    else:
        rows = db.fetch_all(
            "SELECT * FROM jurisdiction_hierarchy ORDER BY circle_name, division_name, section_name LIMIT 250"
        )
    return {"items": rows, "count": len(rows)}


@app.get("/api/reference/sla-rules")
def list_sla_rules() -> dict[str, Any]:
    rows = db.fetch_all("SELECT * FROM sla_rules ORDER BY complaint_type, segment_rural_urban")
    return {"items": rows, "count": len(rows)}


@app.get("/api/samples")
def get_synthetic_samples() -> dict[str, Any]:
    sample_path = Path(ROOT_DIR) / "shared" / "sample_requests" / "intake_samples.json"
    with sample_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/stt/transcribe")
async def transcribe_voice_complaint(
    file: UploadFile = File(...),
    language_hint: str = Form("unknown"),
) -> dict[str, Any]:
    audio_bytes = await file.read()
    out = run_stt_adapter(audio_bytes, file.filename or "audio.wav", language_hint)
    return out.model_dump()


@app.post("/api/complaints", status_code=201)
def create_complaint(req: ComplaintIntakeRequest) -> dict[str, Any]:
    complaint_id = _generate_complaint_id()
    received_at = req.received_at or _now_utc()
    narrative_for_ml = req.corrected_narrative or req.raw_narrative or ""
    safety = evaluate_safety_overlay(narrative_for_ml)

    ph = db._ph()
    created_at = _now_utc().isoformat()
    initial_status = "URGENT_SAFETY_REVIEW" if safety.safety_flag else "OPEN"

    db.execute(
        f"""
        INSERT INTO complaints (
            complaint_id, received_at, source_channel, intake_mode,
            attending_agent_id, capturing_user_id, consumer_category, segment_rural_urban,
            raw_narrative, corrected_narrative, language_hint,
            reported_location_text, reported_circle, reported_division,
            reported_sub_division, reported_section,
            stt_used, stt_model_version, stt_confidence,
            safety_flag, safety_reason, current_status, created_at
        ) VALUES (
            {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph},
            {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph},
            {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}
        )
        """,
        (
            complaint_id,
            received_at.isoformat(),
            req.source_channel,
            req.intake_mode,
            req.attending_agent_id,
            req.capturing_user_id,
            req.consumer_category,
            req.segment_rural_urban,
            req.raw_narrative,
            req.corrected_narrative,
            req.language_hint,
            req.reported_location_text,
            req.reported_circle,
            req.reported_division,
            req.reported_sub_division,
            req.reported_section,
            int(req.stt_used) if not db.uses_postgres else req.stt_used,
            req.stt_model_version,
            req.stt_confidence,
            int(safety.safety_flag) if not db.uses_postgres else safety.safety_flag,
            safety.safety_reason,
            initial_status,
            created_at,
        ),
    )

    pipeline = _run_pipeline_and_store_prediction(
        complaint_id=complaint_id,
        narrative=narrative_for_ml,
        language_hint=req.language_hint,
        intake=req.model_dump(),
        received_at=received_at,
    )

    suggested_office = _suggest_office(pipeline["effective_category"])
    jur_json = json.dumps(pipeline["location"]["jurisdiction"])
    sla_deadline = pipeline["sla"].get("sla_deadline")
    sla_deadline_str = sla_deadline.isoformat() if isinstance(sla_deadline, datetime) else sla_deadline

    db.execute(
        f"""
        UPDATE complaints
        SET assigned_office = {ph},
            final_complaint_type = {ph},
            final_complaint_sub_type = {ph},
            final_jurisdiction_json = {ph},
            sla_deadline = {ph}
        WHERE complaint_id = {ph}
        """,
        (
            suggested_office,
            pipeline["effective_category"],
            pipeline["effective_sub_category"],
            jur_json,
            sla_deadline_str,
            complaint_id,
        ),
    )

    db.append_audit(
        complaint_id=complaint_id,
        actor_id=req.capturing_user_id or req.attending_agent_id or "consumer-portal",
        actor_role="operator" if req.attending_agent_id else "consumer",
        action_type="COMPLAINT_CREATED",
        previous_value=None,
        new_value={
            "source_channel": req.source_channel,
            "intake_mode": req.intake_mode,
            "safety_flag": safety.safety_flag,
            "initial_status": initial_status,
        },
        reason="Initial complaint intake recorded immutably",
    )

    return get_complaint_detail(complaint_id)


@app.get("/api/complaints")
def list_complaints(
    status: str | None = None,
    safety_only: bool = False,
    limit: int = Query(50, ge=1, le=200),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    ph = db._ph()

    if status:
        clauses.append(f"c.current_status = {ph}")
        params.append(status)
    if safety_only:
        clauses.append("c.safety_flag = TRUE" if db.uses_postgres else "c.safety_flag = 1")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.fetch_all(
        f"""
        SELECT c.*,
               p.predicted_category,
               p.classification_confidence,
               p.classification_needs_review,
               p.location_needs_review,
               p.sla_breach_risk,
               p.sla_rule_reference,
               p.estimated_resolution_hours
        FROM complaints c
        LEFT JOIN complaint_predictions p
          ON p.prediction_id = (
              SELECT MAX(p2.prediction_id) FROM complaint_predictions p2 WHERE p2.complaint_id = c.complaint_id
          )
        {where_sql}
        ORDER BY c.safety_flag DESC, c.received_at DESC
        LIMIT {limit}
        """,
        tuple(params),
    )
    return {"items": [_format_complaint_row(r) for r in rows], "count": len(rows)}


@app.get("/api/complaints/{complaint_id}")
def get_complaint_detail(complaint_id: str) -> dict[str, Any]:
    ph = db._ph()
    row = db.fetch_one(f"SELECT * FROM complaints WHERE complaint_id = {ph}", (complaint_id,))
    if not row:
        raise HTTPException(status_code=404, detail="Complaint not found")

    predictions = db.fetch_all(
        f"SELECT * FROM complaint_predictions WHERE complaint_id = {ph} ORDER BY prediction_id DESC",
        (complaint_id,),
    )
    for p in predictions:
        p["classification_alternatives"] = _parse_json_field(p.get("classification_alternatives"), [])
        p["predicted_jurisdiction"] = _parse_json_field(p.get("predicted_jurisdiction"), {})
        p["classification_needs_review"] = bool(p.get("classification_needs_review"))
        p["location_needs_review"] = bool(p.get("location_needs_review"))
        p["sla_needs_review"] = bool(p.get("sla_needs_review"))

    audit = db.fetch_all(
        f"SELECT * FROM complaint_audit_log WHERE complaint_id = {ph} ORDER BY audit_id ASC",
        (complaint_id,),
    )
    for a in audit:
        a["previous_value"] = _parse_json_field(a.get("previous_value"), None)
        a["new_value"] = _parse_json_field(a.get("new_value"), {})

    return {
        "complaint": _format_complaint_row(row),
        "latest_prediction": predictions[0] if predictions else None,
        "predictions": predictions,
        "audit_log": audit,
    }


@app.patch("/api/complaints/{complaint_id}/transcript")
def correct_transcript(complaint_id: str, req: TranscriptCorrectionRequest) -> dict[str, Any]:
    ph = db._ph()
    existing = db.fetch_one(f"SELECT * FROM complaints WHERE complaint_id = {ph}", (complaint_id,))
    if not existing:
        raise HTTPException(status_code=404, detail="Complaint not found")

    prev_text = existing.get("corrected_narrative") or existing.get("raw_narrative")
    safety = evaluate_safety_overlay(req.corrected_narrative)

    db.execute(
        f"""
        UPDATE complaints
        SET corrected_narrative = {ph},
            safety_flag = {ph},
            safety_reason = {ph}
        WHERE complaint_id = {ph}
        """,
        (
            req.corrected_narrative,
            int(safety.safety_flag) if not db.uses_postgres else safety.safety_flag,
            safety.safety_reason or existing.get("safety_reason"),
            complaint_id,
        ),
    )

    received_at = datetime.fromisoformat(str(existing["received_at"]).replace("Z", "+00:00"))
    _run_pipeline_and_store_prediction(
        complaint_id=complaint_id,
        narrative=req.corrected_narrative,
        language_hint=existing["language_hint"],
        intake=existing,
        received_at=received_at,
    )

    db.append_audit(
        complaint_id=complaint_id,
        actor_id=req.operator_id,
        actor_role="operator",
        action_type="TRANSCRIPT_CORRECTED",
        previous_value={"narrative": prev_text},
        new_value={"corrected_narrative": req.corrected_narrative, "safety_flag": safety.safety_flag},
        reason=req.reason,
    )
    return get_complaint_detail(complaint_id)


@app.patch("/api/complaints/{complaint_id}/review")
def operator_or_officer_review(complaint_id: str, req: OfficerOverrideRequest) -> dict[str, Any]:
    ph = db._ph()
    existing = db.fetch_one(f"SELECT * FROM complaints WHERE complaint_id = {ph}", (complaint_id,))
    if not existing:
        raise HTTPException(status_code=404, detail="Complaint not found")

    prev_snapshot = {
        "final_complaint_type": existing.get("final_complaint_type"),
        "final_complaint_sub_type": existing.get("final_complaint_sub_type"),
        "assigned_office": existing.get("assigned_office"),
        "assigned_officer_id": existing.get("assigned_officer_id"),
        "current_status": existing.get("current_status"),
        "final_jurisdiction_json": _parse_json_field(existing.get("final_jurisdiction_json"), {}),
    }

    new_cat = req.final_complaint_type if req.final_complaint_type is not None else existing.get("final_complaint_type")
    new_sub = (
        req.final_complaint_sub_type
        if req.final_complaint_sub_type is not None
        else existing.get("final_complaint_sub_type")
    )
    new_office = req.assigned_office if req.assigned_office is not None else (existing.get("assigned_office") or _suggest_office(new_cat))
    new_officer = req.assigned_officer_id if req.assigned_officer_id is not None else existing.get("assigned_officer_id")
    new_status = req.current_status if req.current_status is not None else existing.get("current_status")
    new_jur = (
        req.final_jurisdiction.model_dump()
        if req.final_jurisdiction is not None
        else _parse_json_field(existing.get("final_jurisdiction_json"), {})
    )

    db.execute(
        f"""
        UPDATE complaints
        SET final_complaint_type = {ph},
            final_complaint_sub_type = {ph},
            assigned_office = {ph},
            assigned_officer_id = {ph},
            current_status = {ph},
            final_jurisdiction_json = {ph}
        WHERE complaint_id = {ph}
        """,
        (new_cat, new_sub, new_office, new_officer, new_status, json.dumps(new_jur), complaint_id),
    )

    db.append_audit(
        complaint_id=complaint_id,
        actor_id=req.actor_id,
        actor_role=req.actor_role,
        action_type="HUMAN_REVIEW_OVERRIDE",
        previous_value=prev_snapshot,
        new_value={
            "final_complaint_type": new_cat,
            "final_complaint_sub_type": new_sub,
            "assigned_office": new_office,
            "assigned_officer_id": new_officer,
            "current_status": new_status,
            "final_jurisdiction_json": new_jur,
        },
        reason=req.reason,
    )
    return get_complaint_detail(complaint_id)


@app.get("/api/dashboard/summary")
def dashboard_summary() -> dict[str, Any]:
    total = (db.fetch_one("SELECT COUNT(*) AS cnt FROM complaints") or {"cnt": 0})["cnt"]
    safety = (
        db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM complaints WHERE safety_flag = TRUE"
            if db.uses_postgres
            else "SELECT COUNT(*) AS cnt FROM complaints WHERE safety_flag = 1"
        )
        or {"cnt": 0}
    )["cnt"]
    by_status = db.fetch_all("SELECT current_status AS label, COUNT(*) AS count FROM complaints GROUP BY current_status")
    by_channel = db.fetch_all("SELECT source_channel AS label, COUNT(*) AS count FROM complaints GROUP BY source_channel")
    high_risk = (
        db.fetch_one(
            """
            SELECT COUNT(*) AS cnt FROM complaints c
            JOIN complaint_predictions p ON p.prediction_id = (
                SELECT MAX(p2.prediction_id) FROM complaint_predictions p2 WHERE p2.complaint_id = c.complaint_id
            )
            WHERE p.sla_breach_risk = 'high' AND c.current_status != 'CLOSED'
            """
        )
        or {"cnt": 0}
    )["cnt"]
    return {
        "total_complaints": total,
        "urgent_safety_alerts": safety,
        "high_sla_risk_open": high_risk,
        "by_status": by_status,
        "by_channel": by_channel,
        "modules_plugged_in": module_availability(),
    }


class OperatorSessionRequest(BaseModel):
    operator_id: str
    operator_name: str
    shift_name: str = "Morning"
    desk_channel: str = "Call Centre"


@app.post("/api/operators/session", status_code=201)
def create_operator_session(req: OperatorSessionRequest) -> dict[str, Any]:
    sid = str(uuid.uuid4())
    now_str = _now_utc().isoformat()
    ph = db._ph()
    db.execute(
        f"""
        INSERT INTO helpline_operator_sessions
        (session_id, operator_id, operator_name, shift_name, desk_channel, signed_in_at, is_active)
        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
        """,
        (sid, req.operator_id, req.operator_name, req.shift_name, req.desk_channel, now_str, True if db.uses_postgres else 1),
    )
    return {
        "session_id": sid,
        "operator_id": req.operator_id,
        "operator_name": req.operator_name,
        "shift_name": req.shift_name,
        "desk_channel": req.desk_channel,
        "signed_in_at": now_str,
        "is_active": True,
    }


@app.get("/api/operators/sessions")
def list_operator_sessions() -> dict[str, Any]:
    rows = db.fetch_all("SELECT * FROM helpline_operator_sessions ORDER BY signed_in_at DESC LIMIT 25")
    for r in rows:
        r["is_active"] = bool(r.get("is_active"))
    return {"items": rows, "count": len(rows)}
