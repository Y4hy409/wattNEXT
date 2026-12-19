# SLA & Resolution-Time Prediction Module (Owner: Kameshwar S)

> **Boundary Note:** This directory contains **Kameshwar S**'s independent Resolution-Time Estimation, SLA Breach Detection, Risk Scoring, and Escalation Recommendation implementation for **Statement 6: Consumer Grievance Intelligence System**.

## NDA & Privacy Compliance
- **No raw datasets, sample rows, generated CSV/Parquet extracts, or trained `.joblib` model binaries are committed to Git.**
- All cached notebook outputs and raw sample rows in `reports/data_inspection_report.md` / `data_inspection_summary.json` are stripped before committing.
- For judge/team runs in private Google Colab, use [notebooks/member3_colab_standalone.ipynb](notebooks/member3_colab_standalone.ipynb) (100% self-contained, zero local `.py` imports, aggregated outputs only). Delete all utility datasets and trained model artifacts by **31 January 2027**.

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
├── notebooks/
│   ├── member3_colab_standalone.ipynb  # 100% self-contained Google Colab notebook
│   ├── member3_training.ipynb          # Modular training & baseline comparison notebook
│   └── member3_sla_pipeline.ipynb      # Fast evaluation, charts & live demo notebook
├── src/
│   ├── data_inspection.py        # Phase 1: dataset & rules schema inspection
│   ├── completion_target.py      # Verified timestamp-to-hours target + exclusion audit
│   ├── sla_rules.py              # Non-mutating OERC rule parser, conflict/working-day guards
│   ├── data_preprocessing.py     # Leakage-safe split validation & preparation
│   ├── feature_engineering.py    # Time, causal outage-burst & train-only OOF encodings
│   ├── resolution_model.py       # Baselines + HGBR / XGBoost / RF / DualRegime regressors
│   ├── sla_breach_model.py       # Baselines + HGBC / XGBoost / BlendedBreachClassifier
│   ├── risk_scoring.py           # Probability -> risk_score (0–100) + Low/Medium/High
│   ├── escalation.py             # Configurable escalation labels + MANUAL_REVIEW fallback
│   ├── prediction_pipeline.py    # predict_member3() batch & hidden-test pipeline
│   ├── evaluation.py             # Regression, classification, calibration & subgroup metrics
│   ├── train_and_evaluate.py     # End-to-end chronological training & evaluation runner
│   └── verify_val_accuracy.py    # Fast (~17s) validation scorer for saved bundle
├── models/                       # Local-only saved bundle (`member3_bundle.joblib`, gitignored)
├── outputs/                      # Local-only generated predictions (gitignored)
├── reports/
│   ├── data_inspection_report.md       # Redacted (no raw sample rows)
│   ├── data_inspection_summary.json    # Redacted (no raw sample rows)
│   ├── evaluation_report.md
│   └── evaluation_summary.json
└── tests/
    ├── test_completion_target.py
    ├── test_sla_rules.py
    ├── test_no_data_leakage.py
    ├── test_prediction_pipeline.py
    └── test_output_schema.py
```

## Selected Models & Verified Validation Performance (`Dec 2025–Jan 2026`)

Trained strictly chronologically on **Apr–Nov 2025** (`738,511` valid resolved complaints) and evaluated on **Dec 2025–Jan 2026** (`90,969` valid resolved; `55,045` matched OERC SLA rows, `55.27%` breach prevalence):

- **Resolution Duration Regression — `HistGradientBoostingRegressor` (`hgbr_mse` on `log1p(hours)`):**
  - MAE = **`80.14 hrs`**, Median AE = **`17.47 hrs`**, RMSE = **`249.11 hrs`**, R² = **`0.3434`**
  - Intake-only fallback (no Member 1 categories): `hgbr_mae` (MAE = `93.18 hrs`, MedAE = `21.29 hrs`)
  - Optional `DualRegimeResolutionRegressor` (fast outages vs long-cycle complaints) is available in `src/resolution_model.py` (`80.28 hrs` overall MAE; improved long-cycle MAE from `340.60` -> `337.93 hrs`).
- **SLA Breach Classification — `BlendedBreachClassifier` (`ensemble_hgbc_50_xgb_50`: 50/50 `HistGradientBoostingClassifier` + `XGBClassifier`):**
  - **Accuracy = `70.23%`** *(vs `55.27%` majority baseline)*
  - **Precision = `0.6999`**, **Recall = `0.8078`**, **F1 = `0.7500`**
  - **ROC-AUC = `0.7620`**, **PR-AUC = `0.7815`**, **Brier = `0.1947`**
  - Risk tiers (observed breach rate): `Low` **`19.63%`** | `Medium` **`51.37%`** | `High` **`74.94%`**
- **Note on dataset ceiling:** `statement_6` contains no complaint text, voice transcript, feeder ID, weather, or crew dispatch state. The empirical Bayes accuracy ceiling on identical intake buckets (`>= 5` rows) is **`75.20%`**.

## Key Findings & Assumptions

1. **`completion_time` Semantics:** `completion_by_date` (date) + `completion_time` (`HH:MM:SS`) form the actual IST completion timestamp (not a pre-computed duration). `actual_resolution_hours = (completion_ts - registration_ts) / 3600.0`.
2. **Pending & Anomalous Records:** Cancelled complaints and pending/on-hold complaints (`NULL` completion dates) are explicitly excluded from resolved-duration regression training and never assigned `0` duration. Negative duration anomalies (`80` in `train`, `11` in `val`) are logged and excluded.
3. **Official SLA Rules (`response_time_rules.parquet`):**
   - `No Power Supply-Individual` matches unambiguously (`6 Hrs` Urban / `24 Hrs` Rural).
   - `Billing Matters` matches unambiguously (`30 days` = `720 Hrs`).
   - `No Power Supply-Area` (`12/24 Hrs` Urban; `24/48 Hrs` Rural), `Supply Issues` (`15/120/180 days`), and `Meter Management / Meter Burnt` (`30 working days` vs `15 days`) have **multiple conflicting OERC rules** without a distinguishing intake field -> marked `ambiguous` -> `MANUAL_REVIEW`.
   - `Meter Faulty`, `Wrong Reading`, and `Emergency` have no direct row in `response_time_rules.parquet` -> `missing` -> `MANUAL_REVIEW`. Safety/urgency priority (`Emergency` / `safety_flag`) stays strictly separate from SLA breach risk.
   - `working days` rules are never converted to 24-hour calendar days without a defined working calendar.
4. **Member 1 Integration Status:** `modules/classification/inference.py` is not yet implemented by Member 1. `reports/evaluation_report.md` reports both Oracle validation (true categories) and Realistic validation using an internal intake-only Member 1 proxy.

## Commands

Run from `wattNEXT-main/` root:

```bash
# 1. Inspect datasets & generate redacted data_inspection_report.md
python -m modules.sla_prediction.src.data_inspection

# 2. Train models chronologically (Apr-Nov 2025 -> Dec 2025-Jan 2026) & evaluate
python -m modules.sla_prediction.src.train_and_evaluate

# 3. Fast accuracy check on saved member3_bundle.joblib (~17s)
python -m modules.sla_prediction.src.verify_val_accuracy

# 4. Run Member 3 unit & integration tests (14 tests)
pytest modules/sla_prediction/tests -v

# 5. Run full WattNEXT integration & contract tests (7 tests)
pytest -v
```
