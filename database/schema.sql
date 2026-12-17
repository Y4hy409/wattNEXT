-- WattNEXT PostgreSQL + PostGIS Schema
-- Author: Mohammed Yahya S (Integration & Full Stack Lead)
-- Principle: Immutable intake records, append-only audit trail, authoritative reference tables.

CREATE EXTENSION IF NOT EXISTS postgis;

-- 1. Authoritative DISCOM Jurisdiction Hierarchy
CREATE TABLE IF NOT EXISTS jurisdiction_hierarchy (
    jurisdiction_id BIGSERIAL PRIMARY KEY,
    discom VARCHAR(64) NOT NULL DEFAULT 'TPCODL',
    circle_name VARCHAR(128) NOT NULL,
    division_name VARCHAR(128) NOT NULL,
    sub_division_name VARCHAR(128) NOT NULL,
    section_name VARCHAR(128) NOT NULL,
    segment_rural_urban VARCHAR(16) NOT NULL CHECK (segment_rural_urban IN ('RURAL', 'URBAN', 'MIXED')),
    centroid GEOMETRY(Point, 4326),
    boundary GEOMETRY(MultiPolygon, 4326),
    effective_from TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    effective_to TIMESTAMPTZ,
    reference_version VARCHAR(64) NOT NULL DEFAULT 'v1-dev',
    UNIQUE (discom, circle_name, division_name, sub_division_name, section_name)
);

CREATE INDEX IF NOT EXISTS idx_jurisdiction_centroid ON jurisdiction_hierarchy USING GIST (centroid);
CREATE INDEX IF NOT EXISTS idx_jurisdiction_section ON jurisdiction_hierarchy (section_name);

-- 2. Verified Landmark & Locality Aliases (for RapidFuzz + PostGIS resolution)
CREATE TABLE IF NOT EXISTS landmark_aliases (
    alias_id BIGSERIAL PRIMARY KEY,
    jurisdiction_id BIGINT NOT NULL REFERENCES jurisdiction_hierarchy(jurisdiction_id),
    alias_text VARCHAR(256) NOT NULL,
    normalized_alias VARCHAR(256) NOT NULL,
    language_tag VARCHAR(32) NOT NULL DEFAULT 'en',
    location_point GEOMETRY(Point, 4326),
    source VARCHAR(64) NOT NULL DEFAULT 'synthetic_dev',
    is_verified BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_landmark_normalized ON landmark_aliases (normalized_alias);

-- 3. Official SLA / Response-Time Rules
CREATE TABLE IF NOT EXISTS sla_rules (
    rule_id VARCHAR(64) PRIMARY KEY,
    complaint_type VARCHAR(128) NOT NULL,
    complaint_sub_type VARCHAR(128),
    segment_rural_urban VARCHAR(16),
    description_of_complaint TEXT NOT NULL,
    specified_period VARCHAR(64),
    sla_hours DOUBLE PRECISION,
    rule_reference VARCHAR(128) NOT NULL,
    effective_from TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Helpline Operator Attendance & Sessions
CREATE TABLE IF NOT EXISTS helpline_operator_sessions (
    session_id UUID PRIMARY KEY,
    operator_id VARCHAR(64) NOT NULL,
    operator_name VARCHAR(128) NOT NULL,
    shift_name VARCHAR(32) NOT NULL,
    desk_channel VARCHAR(64) NOT NULL DEFAULT 'Call Centre',
    signed_in_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    signed_out_at TIMESTAMPTZ,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

-- 5. Immutable Complaint Intake Record
-- Keep channel, intake_mode, attending_agent_id, and capturing_user_id distinct.
CREATE TABLE IF NOT EXISTS complaints (
    complaint_id VARCHAR(32) PRIMARY KEY,
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source_channel VARCHAR(64) NOT NULL,
    intake_mode VARCHAR(32) NOT NULL CHECK (intake_mode IN ('web_form', 'helpline_live', 'voice_upload', 'ivr_transfer', 'structured_import')),
    attending_agent_id VARCHAR(64),
    capturing_user_id VARCHAR(64),
    consumer_category VARCHAR(64) NOT NULL DEFAULT 'DOM_OTH',
    segment_rural_urban VARCHAR(16) NOT NULL DEFAULT 'URBAN',
    raw_narrative TEXT,
    corrected_narrative TEXT,
    language_hint VARCHAR(32) NOT NULL DEFAULT 'unknown',
    reported_location_text VARCHAR(256),
    reported_circle VARCHAR(128),
    reported_division VARCHAR(128),
    reported_sub_division VARCHAR(128),
    reported_section VARCHAR(128),
    stt_used BOOLEAN NOT NULL DEFAULT FALSE,
    stt_model_version VARCHAR(64),
    stt_confidence DOUBLE PRECISION,
    safety_flag BOOLEAN NOT NULL DEFAULT FALSE,
    safety_reason VARCHAR(256),
    current_status VARCHAR(64) NOT NULL DEFAULT 'OPEN',
    assigned_office VARCHAR(128),
    assigned_officer_id VARCHAR(64),
    final_complaint_type VARCHAR(128),
    final_complaint_sub_type VARCHAR(128),
    final_jurisdiction_json JSONB,
    sla_deadline TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints (current_status);
CREATE INDEX IF NOT EXISTS idx_complaints_safety ON complaints (safety_flag) WHERE safety_flag = TRUE;
CREATE INDEX IF NOT EXISTS idx_complaints_received_at ON complaints (received_at DESC);

-- 6. Advisory ML / Module Predictions (never overwrites original complaint)
CREATE TABLE IF NOT EXISTS complaint_predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    complaint_id VARCHAR(32) NOT NULL REFERENCES complaints(complaint_id),
    predicted_category VARCHAR(128),
    predicted_sub_category VARCHAR(128),
    classification_confidence DOUBLE PRECISION,
    classification_alternatives JSONB DEFAULT '[]'::jsonb,
    classification_needs_review BOOLEAN NOT NULL DEFAULT TRUE,
    classification_model_version VARCHAR(64) NOT NULL,
    extracted_location VARCHAR(256),
    matched_place_id VARCHAR(64),
    matched_place_name VARCHAR(256),
    predicted_jurisdiction JSONB DEFAULT '{}'::jsonb,
    location_match_score DOUBLE PRECISION,
    location_needs_review BOOLEAN NOT NULL DEFAULT TRUE,
    location_reference_version VARCHAR(64) NOT NULL,
    estimated_resolution_hours DOUBLE PRECISION,
    sla_deadline TIMESTAMPTZ,
    sla_breach_risk VARCHAR(16) NOT NULL DEFAULT 'unknown',
    risk_probability DOUBLE PRECISION,
    sla_confidence VARCHAR(16) NOT NULL DEFAULT 'low',
    sla_rule_reference VARCHAR(128),
    sla_needs_review BOOLEAN NOT NULL DEFAULT TRUE,
    sla_model_version VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. Append-Only Audit Trail for Transcript Edits, Human Overrides & Status Changes
CREATE TABLE IF NOT EXISTS complaint_audit_log (
    audit_id BIGSERIAL PRIMARY KEY,
    complaint_id VARCHAR(32) NOT NULL REFERENCES complaints(complaint_id),
    actor_id VARCHAR(64) NOT NULL,
    actor_role VARCHAR(32) NOT NULL CHECK (actor_role IN ('consumer', 'operator', 'officer', 'system')),
    action_type VARCHAR(64) NOT NULL,
    previous_value JSONB,
    new_value JSONB NOT NULL,
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_complaint ON complaint_audit_log (complaint_id, created_at ASC);
