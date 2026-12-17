"""Database access layer for WattNEXT.

Supports PostgreSQL (+PostGIS) when `WATTNEXT_DATABASE_URL` is configured,
and falls back cleanly to local SQLite so the application and tests run
with zero external database setup.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.app.config import settings
from database.seed_reference_data import load_reference_bundle

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS jurisdiction_hierarchy (
    jurisdiction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    discom TEXT NOT NULL DEFAULT 'TPCODL',
    circle_name TEXT NOT NULL,
    division_name TEXT NOT NULL,
    sub_division_name TEXT NOT NULL,
    section_name TEXT NOT NULL,
    segment_rural_urban TEXT NOT NULL,
    reference_version TEXT NOT NULL DEFAULT 'synthetic-dev-v1',
    UNIQUE (discom, circle_name, division_name, sub_division_name, section_name)
);

CREATE TABLE IF NOT EXISTS sla_rules (
    rule_id TEXT PRIMARY KEY,
    complaint_type TEXT NOT NULL,
    complaint_sub_type TEXT,
    segment_rural_urban TEXT,
    description_of_complaint TEXT NOT NULL,
    specified_period TEXT,
    sla_hours REAL,
    rule_reference TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS helpline_operator_sessions (
    session_id TEXT PRIMARY KEY,
    operator_id TEXT NOT NULL,
    operator_name TEXT NOT NULL,
    shift_name TEXT NOT NULL,
    desk_channel TEXT NOT NULL DEFAULT 'Call Centre',
    signed_in_at TEXT NOT NULL,
    signed_out_at TEXT,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS complaints (
    complaint_id TEXT PRIMARY KEY,
    received_at TEXT NOT NULL,
    source_channel TEXT NOT NULL,
    intake_mode TEXT NOT NULL,
    attending_agent_id TEXT,
    capturing_user_id TEXT,
    consumer_category TEXT NOT NULL DEFAULT 'DOM_OTH',
    segment_rural_urban TEXT NOT NULL DEFAULT 'URBAN',
    raw_narrative TEXT,
    corrected_narrative TEXT,
    language_hint TEXT NOT NULL DEFAULT 'unknown',
    reported_location_text TEXT,
    reported_circle TEXT,
    reported_division TEXT,
    reported_sub_division TEXT,
    reported_section TEXT,
    stt_used INTEGER NOT NULL DEFAULT 0,
    stt_model_version TEXT,
    stt_confidence REAL,
    safety_flag INTEGER NOT NULL DEFAULT 0,
    safety_reason TEXT,
    current_status TEXT NOT NULL DEFAULT 'OPEN',
    assigned_office TEXT,
    assigned_officer_id TEXT,
    final_complaint_type TEXT,
    final_complaint_sub_type TEXT,
    final_jurisdiction_json TEXT,
    sla_deadline TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS complaint_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id TEXT NOT NULL,
    predicted_category TEXT,
    predicted_sub_category TEXT,
    classification_confidence REAL,
    classification_alternatives TEXT DEFAULT '[]',
    classification_needs_review INTEGER NOT NULL DEFAULT 1,
    classification_model_version TEXT NOT NULL,
    extracted_location TEXT,
    matched_place_id TEXT,
    matched_place_name TEXT,
    predicted_jurisdiction TEXT DEFAULT '{}',
    location_match_score REAL,
    location_needs_review INTEGER NOT NULL DEFAULT 1,
    location_reference_version TEXT NOT NULL,
    estimated_resolution_hours REAL,
    sla_deadline TEXT,
    sla_breach_risk TEXT NOT NULL DEFAULT 'unknown',
    risk_probability REAL,
    sla_confidence TEXT NOT NULL DEFAULT 'low',
    sla_rule_reference TEXT,
    sla_needs_review INTEGER NOT NULL DEFAULT 1,
    sla_model_version TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS complaint_audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action_type TEXT NOT NULL,
    previous_value TEXT,
    new_value TEXT NOT NULL,
    reason TEXT,
    created_at TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thin database helper supporting SQLite locally and PostgreSQL in Docker/prod."""

    def __init__(self, sqlite_path: str | None = None, database_url: str | None = None) -> None:
        self.database_url = database_url if database_url is not None else settings.database_url
        self.sqlite_path = sqlite_path or settings.sqlite_path
        self.uses_postgres = self.database_url.startswith("postgresql")

    @contextmanager
    def connect(self) -> Iterator[Any]:
        if self.uses_postgres:
            import psycopg
            from psycopg.rows import dict_row

            dsn = self.database_url.replace("postgresql+psycopg://", "postgresql://")
            conn = psycopg.connect(dsn, row_factory=dict_row)
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        else:
            Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _ph(self) -> str:
        return "%s" if self.uses_postgres else "?"

    def init_and_seed(self) -> None:
        if not self.uses_postgres:
            with self.connect() as conn:
                conn.executescript(SQLITE_SCHEMA)

        bundle = load_reference_bundle(settings.statement_6_dir or None)
        ph = self._ph()
        with self.connect() as conn:
            cur = conn.cursor()
            for item in bundle.get("jurisdictions", []):
                if self.uses_postgres:
                    cur.execute(
                        f"""
                        INSERT INTO jurisdiction_hierarchy
                        (discom, circle_name, division_name, sub_division_name, section_name, segment_rural_urban, reference_version)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                        ON CONFLICT DO NOTHING
                        """,
                        (
                            item.get("discom", "TPCODL"),
                            item["circle_name"],
                            item["division_name"],
                            item["sub_division_name"],
                            item["section_name"],
                            item.get("segment_rural_urban", "URBAN"),
                            item.get("reference_version", "synthetic-dev-v1"),
                        ),
                    )
                else:
                    cur.execute(
                        f"""
                        INSERT OR IGNORE INTO jurisdiction_hierarchy
                        (discom, circle_name, division_name, sub_division_name, section_name, segment_rural_urban, reference_version)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                        """,
                        (
                            item.get("discom", "TPCODL"),
                            item["circle_name"],
                            item["division_name"],
                            item["sub_division_name"],
                            item["section_name"],
                            item.get("segment_rural_urban", "URBAN"),
                            item.get("reference_version", "synthetic-dev-v1"),
                        ),
                    )

            for rule in bundle.get("sla_rules", []):
                if self.uses_postgres:
                    cur.execute(
                        f"""
                        INSERT INTO sla_rules
                        (rule_id, complaint_type, complaint_sub_type, segment_rural_urban, description_of_complaint, specified_period, sla_hours, rule_reference)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                        ON CONFLICT (rule_id) DO NOTHING
                        """,
                        (
                            rule["rule_id"],
                            rule["complaint_type"],
                            rule.get("complaint_sub_type"),
                            rule.get("segment_rural_urban"),
                            rule["description_of_complaint"],
                            rule.get("specified_period"),
                            rule.get("sla_hours"),
                            rule["rule_reference"],
                        ),
                    )
                else:
                    cur.execute(
                        f"""
                        INSERT OR IGNORE INTO sla_rules
                        (rule_id, complaint_type, complaint_sub_type, segment_rural_urban, description_of_complaint, specified_period, sla_hours, rule_reference)
                        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                        """,
                        (
                            rule["rule_id"],
                            rule["complaint_type"],
                            rule.get("complaint_sub_type"),
                            rule.get("segment_rural_urban"),
                            rule["description_of_complaint"],
                            rule.get("specified_period"),
                            rule.get("sla_hours"),
                            rule["rule_reference"],
                        ),
                    )

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)

    def append_audit(
        self,
        complaint_id: str,
        actor_id: str,
        actor_role: str,
        action_type: str,
        previous_value: dict[str, Any] | None,
        new_value: dict[str, Any],
        reason: str | None = None,
    ) -> None:
        ph = self._ph()
        self.execute(
            f"""
            INSERT INTO complaint_audit_log
            (complaint_id, actor_id, actor_role, action_type, previous_value, new_value, reason, created_at)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            """,
            (
                complaint_id,
                actor_id,
                actor_role,
                action_type,
                json.dumps(previous_value) if previous_value is not None else None,
                json.dumps(new_value),
                reason,
                _now_iso(),
            ),
        )


db = Database()
