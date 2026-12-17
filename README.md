# WattNEXT — Consumer Grievance Intelligence System

**Odisha Energy Innovation Hackathon 2027 — Statement 6**  
**Team Lead / Integration & Full Stack:** Mohammed Yahya S  
**Module Owners:**  
- **Kavi Priya J** — Complaint Classification (`modules/classification/`)  
- **Noel Joshua F** — Location & Jurisdiction Resolution (`modules/location/`)  
- **Kameshwar S** — SLA & Resolution-Time Intelligence (`modules/sla_prediction/`)

## Architecture & Team Boundaries

This repository contains the **integration, full-stack application, database schema, shared module contracts, and deployment scaffold** owned by the Team Lead (Mohammed Yahya S), designed so each ML/NLP module owner can develop and test independently under `modules/` and plug directly into the backend via `shared/contracts.py`.

### Stack
- **Frontend:** React + TypeScript + Tailwind CSS (`frontend/`)
- **Backend:** Python + FastAPI (`backend/`)
- **Database:** PostgreSQL + PostGIS (`database/schema.sql`, with automatic local SQLite fallback for zero-dependency local development)
- **ML / NLP / Location / STT Adapters:** Pluggable local adapters under `backend/app/adapters/` consuming `modules/*` contracts (no external generative AI APIs).
- **Deployment:** Docker Compose (`docker-compose.yml`)

## Data Privacy & Challenge Rules
- **No dataset files (`statement_6/`) are committed to this repository.** Keep `statement_6/` outside git or ignored via `.gitignore`.
- All sample fixtures in `data/synthetic_samples/` and `shared/sample_requests/` are **clearly labelled synthetic development examples** — never real consumer or utility records.
- Official jurisdiction hierarchies and OERC/utility response-time rules remain authoritative; ML predictions are advisory and always allow human operator review and override.

## Quickstart (Local Development without Docker)

### 1. Backend (FastAPI)
```bash
cd WattNEXT
pip install -r requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs`

### 2. Frontend (React + TypeScript + Tailwind)
```bash
cd WattNEXT/frontend
npm install
npm run dev
```
Dashboard: `http://localhost:5173`

### 3. Tests
```bash
cd WattNEXT
pytest
```

## Quickstart (Docker Compose with PostgreSQL + PostGIS)
```bash
cd WattNEXT
docker compose up --build
```
