# SLA & Resolution-Time Prediction Module (Owner: Kameshwar S)

> **Boundary Note:** This directory contains **Kameshwar S**'s independent Resolution-Time Estimation, SLA Breach Detection, Risk Scoring, and Escalation Recommendation implementation for **Statement 6: Consumer Grievance Intelligence System**.

## Integration Entry Points

1. **FastAPI Live Adapter (`modules/sla_prediction/inference.py`):**
   - `predict_sla(payload: dict) -> dict`
   - Conforms strictly to [shared/contracts.py](../../shared/contracts.py) (`SlaPredictionInput` -> `SlaPredictionOutput`).
   - Automatically discovered by `backend/app/adapters/module_adapters.py`.
2. **Batch / Hidden-Test Pipeline (`modules/sla_prediction/src/prediction_pipeline.py`):**
   - `predict_member3(intake_data, member1_predictions, model_bundle, sla_rules)`
   - Consumes Member 1 predicted `(complaint_type, complaint_sub_type)` and intake-only features (`complaint_id`, `complaint_date`, `complaint_time`, `source`, hierarchy, `segment_rural_urban`, `category`), never reading withheld outcome columns.

## Architecture & Directory Layout

```text
modules/sla_prediction/
├── README.md
├── requirements.txt
├── inference.py                  # FastAPI contract entry point: predict_sla()
├── config/
│   ├── config.yaml               # Dataset paths, chronological split, features, seed
│   ├── sla_mapping.yaml          # Explicit mapping to official OERC response_time_rules
│   └── risk_thresholds.yaml      # Configurable risk tiers & escalation policy
├── src/
│   ├── data_inspection.py        # Phase 1: dataset & rules schema inspection
│   ├── completion_target.py      # Verified timestamp-to-hours target + exclusion audit
│   ├── sla_rules.py              # Non-mutating OERC rule parser, conflict/working-day guards
│   ├── data_preprocessing.py     # Leakage-safe split validation & preparation
│   ├── feature_engineering.py    # Strictly pre-outcome intake & calendar features
│   ├── resolution_model.py       # Baselines + HGBR / XGBoost / Random Forest regressors
│   ├── sla_breach_model.py       # Baselines + calibrated SLA breach classifiers
│   ├── risk_scoring.py           # Probability -> risk_score (0–100) + Low/Medium/High
│   ├── escalation.py             # Configurable escalation labels + MANUAL_REVIEW fallback
│   ├── prediction_pipeline.py    # predict_member3() batch & hidden-test pipeline
│   ├── evaluation.py             # Regression, classification, calibration & subgroup metrics
│   └── train_and_evaluate.py     # End-to-end chronological training & evaluation runner
├── models/                       # Saved trained bundle (`member3_bundle.joblib`, gitignored)
├── outputs/
│   ├── validation_predictions/   # Gitignored validation outputs
│   └── hidden_test_predictions/  # Gitignored hidden-test outputs
├── reports/
│   ├── data_inspection_report.md
│   ├── data_inspection_summary.json
│   ├── evaluation_report.md
│   └── evaluation_summary.json
└── tests/
    ├── test_completion_target.py
    ├── test_sla_rules.py
    ├── test_no_data_leakage.py
    ├── test_prediction_pipeline.py
    └── test_output_schema.py
```

## Key Verified Findings & Assumptions

1. **`completion_time` Semantics:** `completion_by_date` (date) + `completion_time` (`HH:MM:SS`) together form the actual IST completion timestamp (not a pre-computed duration). `actual_resolution_hours = (completion_ts - registration_ts) / 3600.0`.
2. **Pending & Anomalous Records:** Cancelled complaints and pending/on-hold complaints (`NULL` completion dates) are explicitly excluded from resolved-duration regression training and never assigned `0` duration. Negative duration anomalies (`80` in `train`, `11` in `val`) are logged and excluded.
3. **Official SLA Rules (`response_time_rules.parquet`):**
   - `No Power Supply-Individual` matches unambiguously (`6 Hrs` Urban / `24 Hrs` Rural).
   - `Billing Matters` matches unambiguously (`30 days` = `720 Hrs`).
   - `No Power Supply-Area` (`12/24 Hrs` Urban; `24/48 Hrs` Rural), `Supply Issues` (`15/120/180 days`), and `Meter Management / Meter Burnt` (`30 working days` vs `15 days`) have **multiple conflicting OERC rules** without a distinguishing intake field, so they are surfaced explicitly as `ambiguous` -> `MANUAL_REVIEW` rather than silently picking one deadline.
   - `Meter Faulty`, `Wrong Reading`, and `Emergency` have no direct row in `response_time_rules.parquet` -> `missing` -> `MANUAL_REVIEW`. Safety/urgency priority (`Emergency` / `safety_flag`) remains strictly separate from SLA breach risk.
   - `working days` rules are never converted to 24-hour calendar days without a defined working calendar.
4. **Member 1 Integration Status:** `modules/classification/inference.py` is not yet implemented by Member 1. Therefore, `reports/evaluation_report.md` reports **both** Oracle validation (using actual `complaint_type`/`complaint_sub_type`) and a Realistic validation using an internal intake-only Member 1 proxy classifier.

## Commands

Run from `wattNEXT-main/` root:

```bash
# 1. Inspect datasets & generate data_inspection_report.md
python -m modules.sla_prediction.src.data_inspection

# 2. Train models chronologically (Apr-Nov 2025 -> Dec 2025-Jan 2026) & evaluate
python -m modules.sla_prediction.src.train_and_evaluate

# 3. Run Member 3 unit & integration tests
pytest modules/sla_prediction/tests

# 4. Run full WattNEXT test suite
pytest
```
