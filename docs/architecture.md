# WattNEXT Integration Architecture

**Owner:** Mohammed Yahya S (Integration & Full Stack Lead)

## End-to-End Pipeline

1. **Multi-Channel Intake (`POST /api/complaints`)**
   - Captures web portal submissions, live helpline calls, voice uploads (`POST /api/stt/transcribe`), IVR transfers, or structured imports.
   - Preserves `source_channel`, `intake_mode`, `attending_agent_id`, and `capturing_user_id` separately.
   - Stores original complaint intake record immutably.

2. **Cross-Cutting Safety Overlay (Deterministic, Pre-ML)**
   - Runs immediately on intake narrative (English, Odia, Romanized Odia keywords such as `fire`, `spark`, `shock`, `snapped wire`, `live wire`, `hospital`, `accident`, `nia`, `current lagila`).
   - Flags `safety_flag = true` without waiting for low-confidence ML classification.

3. **Pluggable Module Adapters (`backend/app/adapters/`)**
   - **Classification Adapter (`modules/classification/`)** — Owned by Kavi Priya J.
   - **Location & Jurisdiction Adapter (`modules/location/`)** — Owned by Noel Joshua F.
   - **SLA & Resolution-Time Adapter (`modules/sla_prediction/`)** — Owned by Kameshwar S.
   - **STT Adapter (`modules/stt/`)** — App intake & transcript correction UI owned by Yahya; model evaluation owned by Kavi.
   - When a teammate's module package is not yet installed/registered, the integration adapter returns an explicit stub/advisory output (`is_stub=True`, `needs_human_review=True`) conforming to `shared/contracts.py`.

4. **Human Authority & Append-Only Audit Log**
   - Operators verify/correct STT transcripts (`PATCH /api/complaints/{id}/transcript`).
   - Operators and DISCOM officers review, confirm, or override category, jurisdiction, office routing, and status (`PATCH /api/complaints/{id}/review`).
   - Every modification appends an immutable row to `complaint_audit_log`.
