# Member 3 Chronological Validation & Operational Evaluation Report

> **Integration Dependency Note:** `MISSING (modules/classification/inference.py not yet implemented by Member 1)`. Therefore, we report **both** Oracle validation (using true `complaint_type`/`complaint_sub_type`) and a Realistic validation using an internal intake-only Member 1 proxy classifier. Oracle metrics must **never** be presented as expected hidden-test performance.

## 1. Target Eligibility & Exclusions

- **train**: total=742,132, valid_resolved=738,511 (99.5121%), excluded_cancelled=3,480, excluded_pending_or_open=61, excluded_negative_duration=80, excluded_invalid_ts=0
- **val**: total=91,685, valid_resolved=90,969 (99.2191%), excluded_cancelled=633, excluded_pending_or_open=72, excluded_negative_duration=11, excluded_invalid_ts=0

## 2. Resolution Duration Regression (Chronological Val: Dec 2025–Jan 2026)

Selected regressor: **`hgbr_mse`**

| Model | MAE (hrs) | RMSE (hrs) | Median AE (hrs) | R² |
|---|---:|---:|---:|---:|
| `global_median_baseline` | 105.1626 | 320.1328 | 22.1042 | -0.0844 |
| `segmented_median_baseline` | 104.48 | 288.1327 | 18.9692 | 0.1215 |
| `ridge_log1p_baseline` | 108.2289 | 324.2681 | 18.0887 | -0.1126 |
| `hgbr_mae` | 87.1656 | 261.5218 | 19.1116 | 0.2763 |
| `hgbr_mse` | 80.1373 | 249.1067 | 17.4692 | 0.3434 |
| `xgboost` | 121.7725 | 327.5499 | 19.5729 | -0.1352 |
| `random_forest` | 85.2579 | 258.8697 | 20.4279 | 0.2909 |
| `intake_only_hgbr_mae_no_member1` | 93.1769 | 269.0307 | 21.2905 | 0.2342 |

### Subgroup Regression Error (Selected Model on Val)

| Type | SubType | N | MAE (hrs) | Median AE (hrs) | Low Sample? |
|---|---|---:|---:|---:|---|
| `No Power Supply-Individual` | `No Power Supply-Individual` | 54,525 | 32.3181 | 13.9041 | False |
| `No Power Supply-Area` | `No Power Supply-Area` | 22,092 | 32.3519 | 11.4494 | False |
| `Supply Issues` | `Low Voltage` | 5,123 | 199.9367 | 152.5637 | False |
| `Meter Management` | `Meter Faulty` | 4,209 | 519.009 | 331.2678 | False |
| `Supply Issues` | `Voltage Fluctuation` | 3,351 | 248.5047 | 216.4247 | False |
| `Meter Management` | `Meter Burnt` | 565 | 664.7225 | 396.3907 | False |
| `Billing Matters` | `Bill Revision` | 519 | 617.5522 | 255.8992 | False |
| `Supply Issues` | `High Voltage` | 260 | 237.7722 | 206.1697 | False |
| `Emergency` | `Fire/Accident/Hospital Electricity Issue` | 225 | 6.5332 | 3.7104 | False |
| `Meter Reading` | `Wrong Reading` | 99 | 121.1807 | 55.4869 | False |
| `Billing Matters` | `Arrears wrong` | 1 | 253.7389 | 253.7389 | True |

| Segment | N | MAE (hrs) | Median AE (hrs) |
|---|---:|---:|---:|
| `RURAL` | 62,850 | 95.6737 | 24.8614 |
| `URBAN` | 28,119 | 45.411 | 5.9565 |

## 3. SLA Breach Classification (Matched OERC Rules on Val)

Val rule match counts: `{'matched': 55271, 'ambiguous': 31476, 'missing': 4938}`
Selected classifier: **`hgbc_raw`**

| Model | Accuracy | Prevalence | Pred Rate | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority_class_baseline` | 0.5527 | 0.5527 | 1.0 | 0.5527 | 1.0 | 0.7119 | 0.5 | 0.5527 | 0.2473 |
| `deterministic_regression_baseline` | 0.6979 | 0.5527 | 0.6414 | 0.6954 | 0.807 | 0.747 | 0.7505 | 0.7574 | 0.2052 |
| `logistic_regression_baseline` | 0.6751 | 0.5527 | 0.6137 | 0.6856 | 0.7613 | 0.7215 | 0.7339 | 0.7581 | 0.2051 |
| `hgbc_raw` | 0.7005 | 0.5527 | 0.6311 | 0.7007 | 0.8 | 0.747 | 0.7608 | 0.7801 | 0.1953 |
| `hgbc_calibrated` | 0.6837 | 0.5527 | 0.7054 | 0.6676 | 0.852 | 0.7486 | 0.741 | 0.7568 | 0.2051 |
| `xgboost_raw` | 0.6996 | 0.5527 | 0.6443 | 0.6958 | 0.8111 | 0.7491 | 0.7606 | 0.7799 | 0.1953 |
| `xgboost_calibrated` | 0.6883 | 0.5527 | 0.6847 | 0.6761 | 0.8374 | 0.7481 | 0.7472 | 0.7634 | 0.2034 |
| `random_forest_calibrated` | 0.6728 | 0.5527 | 0.7287 | 0.6547 | 0.8631 | 0.7446 | 0.7276 | 0.7426 | 0.2091 |

### Calibration Bins (Selected Classifier on Val)

| Predicted Prob Bin | Count | Mean Pred Prob | Observed Breach Rate |
|---|---:|---:|---:|
| `[0.0, 0.1)` | 2,265 | 0.0689 | 0.0636 |
| `[0.1, 0.2)` | 3,963 | 0.1509 | 0.1413 |
| `[0.2, 0.3)` | 3,736 | 0.2507 | 0.2746 |
| `[0.3, 0.4)` | 4,522 | 0.3519 | 0.364 |
| `[0.4, 0.5)` | 5,822 | 0.4519 | 0.4655 |
| `[0.5, 0.6)` | 6,475 | 0.5507 | 0.5608 |
| `[0.6, 0.7)` | 8,384 | 0.6526 | 0.6344 |
| `[0.7, 0.8)` | 11,209 | 0.7484 | 0.7104 |
| `[0.8, 0.9)` | 5,822 | 0.8431 | 0.8294 |
| `[0.9, 1.0]` | 2,847 | 0.9302 | 0.9122 |

### Risk Tier Operational Analysis (Val, Oracle Categories)

| Risk Tier | Total Count | Evaluable Breach Count | Observed Breach Rate |
|---|---:|---:|---:|
| `Low` | 12,205 | 12,109 | 0.2025 |
| `Medium` | 18,651 | 18,540 | 0.5226 |
| `High` | 24,415 | 24,396 | 0.7495 |
| `MANUAL_REVIEW` | 36,414 | 0 | None |

## 4. Realistic End-to-End Evaluation (Internal Intake-Only Proxy for Member 1)

- Internal Member 1 proxy `(complaint_type, complaint_sub_type)` exact-pair accuracy on val: **0.6802**
- Realistic Regression (val): MAE=`95.78` hrs, MedAE=`18.6961` hrs, RMSE=`279.43` hrs
- Realistic Breach Classification (on matched proxy-predicted rows): Accuracy=`0.6989`, Precision=`0.6986`, Recall=`0.7956`, F1=`0.744`, PR-AUC=`0.7783`, ROC-AUC=`0.76`

## 5. Hidden-Test Pipeline Output (`test/complaints.parquet`)

- Output rows: **122,466** (1-to-1 with input `complaint_id`, zero withheld fields used)
- Predicted resolution hours (intake-only mode pending Member 1): median=`29.5403` hrs, mean=`62.2929` hrs
- Escalation counts: `{'MANUAL_REVIEW': 122466}`
