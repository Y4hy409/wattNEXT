# Dataset Profile Summary (`statement_6`)

> **Privacy Note:** Raw challenge data (`statement_6/`) is kept strictly local and never committed to git. This summary documents only schema structure and aggregate observations needed for system integration.

## 1. Splits & Date Ranges
- **`train/complaints.parquet`**: `742,132` rows (`2025-04-01` to `2025-11-30`), 16 columns.
- **`val/complaints.parquet`**: `91,685` rows (`2025-12-01` to `2026-01-31`), 16 columns.
- **`test/complaints.parquet`**: `122,466` rows (`2026-02-01` to `2026-03-31`), 10 intake columns only (`complaint_type`, `complaint_sub_type`, `complaint_status`, `completion_by_date`, `completion_time`, `office_that_resolved_it` are withheld).
- **`reference/response_time_rules.parquet`**: `23` rows (`description_of_complaint`, `specified_period`; `34.8%` null periods).

## 2. Critical Integration Findings
1. **No Complaint Narrative or Audio Transcripts in `statement_6`**:
   - Historical records only contain structured intake fields (`complaint_id`, `complaint_date`, `complaint_time`, `source`, `circle_name`, `division_name`, `sub_division_name`, `section_name`, `segment_rural_urban`, `category`).
   - Therefore, the integration layer (`backend/`) supports **both**:
     - a **Structured Intake Path** (for records without narrative text), and
     - a **Narrative / Voice STT Path** (for live helpline calls, web portal submissions, and voice uploads).
2. **Jurisdiction Hierarchy Coverage**:
   - `5` circles, `20` divisions, `65` sub-divisions, `246` sections across `train`, `val`, and `test`.
   - `0` unseen circles, divisions, sub-divisions, or sections in `val` or `test` compared to `train`.
3. **Target Taxonomy Observed in `train`**:
   - `complaint_type` (`7` classes): `No Power Supply-Individual` (`380,939`), `No Power Supply-Area` (`236,897`), `Supply Issues` (`95,726`), `Meter Management` (`21,347`), `Billing Matters` (`5,264`), `Emergency` (`1,437`), `Meter Reading` (`522`).
   - `complaint_sub_type` (`11` classes).
   - `office_that_resolved_it` (`3` offices): `Section Office`, `Meter Management Group`, `Billing Group`.
4. **Resolution Duration Characteristics (`train`)**:
   - Overall median duration: `24.95` hours; mean: `239.09` hours; 95th percentile: `1,193.51` hours.
   - `80` records have negative duration (`min = -22.31` hrs) due to timestamp anomalies — SLA/duration training must filter or flag anomalies.
   - Strong `URBAN` vs `RURAL` difference (e.g., `No Power Supply-Individual` median `5.87` hrs urban vs `31.12` hrs rural; `Emergency` `1.89` hrs urban vs `6.50` hrs rural).
