# Member 3 Data Inspection Report (`statement_6`)

Source directory: `e:\wattNEXT-main\drive-download-20261217T153106Z-1-001`

## 1. Files Discovered

| Relative Path | Format | Size (bytes) |
|---|---|---:|
| `DATA_DICTIONARY.md` | `.md` | 2,183 |
| `readable/response_time_rules.csv` | `.csv` | 1,160 |
| `readable/response_time_rules_table.md` | `.md` | 1,490 |
| `readable/test_complaints.csv` | `.csv` | 16,558,975 |
| `README.md` | `.md` | 2,364 |
| `reference/response_time_rules.csv` | `.csv` | 1,160 |
| `reference/response_time_rules.parquet` | `.parquet` | 1,149 |
| `samples/complaints.csv` | `.csv` | 122,323 |
| `samples/response_time_rules.csv` | `.csv` | 1,160 |
| `test/complaints.csv` | `.csv` | 16,558,975 |
| `test/complaints.parquet` | `.parquet` | 825,828 |
| `train/complaints.csv` | `.csv` | 181,703,499 |
| `train/complaints.parquet` | `.parquet` | 8,230,351 |
| `val/complaints.csv` | `.csv` | 22,596,411 |
| `val/complaints.parquet` | `.parquet` | 1,036,258 |

## 2. Dataset Dimensions, Schemas & Date Ranges

- **train**: **742,132 rows**, **16 columns**, date range `2025-04-01 00:00:00` to `2025-11-30 00:00:00`, duplicate IDs = 0, invalid registration timestamps = 0
- **val**: **91,685 rows**, **16 columns**, date range `2025-12-01 00:00:00` to `2026-01-31 00:00:00`, duplicate IDs = 0, invalid registration timestamps = 0
- **test**: **122,466 rows**, **10 columns**, date range `2026-02-01 00:00:00` to `2026-03-31 00:00:00`, duplicate IDs = 0, invalid registration timestamps = 0

### Schema & Missing Values (`train` vs `val` vs `test`)

| Column | Type | Train Null % | Val Null % | Test Null % | Available at Inference? |
|---|---|---:|---:|---:|---|
| `complaint_id` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `complaint_date` | `TIMESTAMP` | 0.0% | 0.0% | 0.0% | YES |
| `complaint_time` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `source` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `complaint_type` | `VARCHAR` | 0.0% | 0.0% | WITHHELD | NO (withheld target/outcome) |
| `complaint_sub_type` | `VARCHAR` | 0.0% | 0.0% | WITHHELD | NO (withheld target/outcome) |
| `complaint_status` | `VARCHAR` | 0.0% | 0.0% | WITHHELD | NO (withheld target/outcome) |
| `completion_by_date` | `TIMESTAMP` | 0.0082% | 0.0785% | WITHHELD | NO (withheld target/outcome) |
| `completion_time` | `VARCHAR` | 0.0% | 0.0% | WITHHELD | NO (withheld target/outcome) |
| `circle_name` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `division_name` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `sub_division_name` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `section_name` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `segment_rural_urban` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `category` | `VARCHAR` | 0.0% | 0.0% | 0.0% | YES |
| `office_that_resolved_it` | `VARCHAR` | 0.0% | 0.0% | WITHHELD | NO (withheld target/outcome) |

## 3. Cross-Split Integrity Checks

- **Train & Val schema exact match:** `True`
- **Fields withheld in `test`:** `complaint_type`, `complaint_sub_type`, `complaint_status`, `completion_by_date`, `completion_time`, `office_that_resolved_it`
- **Cross-period duplicate complaint IDs:** train∩val=0, val∩test=0, train∩test=0

### Unseen Categories vs `train`

| Column | Unseen in `val` | Unseen in `test` |
|---|---:|---:|
| `source` | 0 | 1 |
| `circle_name` | 0 | 0 |
| `division_name` | 0 | 0 |
| `sub_division_name` | 0 | 0 |
| `section_name` | 0 | 0 |
| `segment_rural_urban` | 0 | 0 |
| `category` | 0 | 1 |

## 4. Critical `completion_time` & Resolution Duration Check

Inspection of `train` and `val` confirms:
- `completion_by_date` is a `TIMESTAMP` (date component, midnight `00:00:00`) and `completion_time` is a `VARCHAR` (`HH:MM:SS`) representing the **actual completion clock time** in IST — NOT a pre-calculated duration.
- `complaint_date` + `complaint_time` similarly give the registration timestamp in IST.
- Therefore, actual resolution duration must be calculated as:
  `actual_resolution_hours = (completion_timestamp - registration_timestamp) in seconds / 3600.0`

### Sample Records (`train`)

> *Redacted for NDA compliance — no raw sample rows are committed to Git.*

### Duration Summary (`train`)

- Total rows: **742,132** | Invalid timestamps: **61** | Negative durations: **80** | Zero durations: **0** | Positive durations: **741,991**
- Min: `-22.3128` hrs | P25: `6.0175` hrs | Median: `24.9519` hrs | Mean: `239.0875` hrs | P75: `137.7117` hrs | P95: `1193.5138` hrs | Max: `12174.9561` hrs

| Status | Count | Null Dur | Neg Dur | Zero Dur | Median (hrs) |
|---|---:|---:|---:|---:|---:|
| `Notification Closed` | 738,467 | 0 | 79 | 0 | 24.7444 |
| `Notification Cancelled` | 3,480 | 0 | 0 | 0 | 2256.9 |
| `Notification Process Complete` | 124 | 0 | 1 | 0 | 106.6193 |
| `Notification on Hold` | 36 | 36 | 0 | 0 | None |
| `Returned to MBC` | 17 | 17 | 0 | 0 | None |
| `Service Order Creation Pending` | 4 | 4 | 0 | 0 | None |
| `Proceed without SO` | 3 | 3 | 0 | 0 | None |
| `Service Ord Data Entry Pending` | 1 | 1 | 0 | 0 | None |

### Duration Summary (`val`)

- Total rows: **91,685** | Invalid timestamps: **72** | Negative durations: **11** | Zero durations: **0** | Positive durations: **91,602**
- Min: `-18.4844` hrs | P25: `5.7936` hrs | Median: `25.3706` hrs | Mean: `133.5102` hrs | P75: `87.7144` hrs | P95: `601.4512` hrs | Max: `8053.1633` hrs

| Status | Count | Null Dur | Neg Dur | Zero Dur | Median (hrs) |
|---|---:|---:|---:|---:|---:|
| `Notification Closed` | 90,960 | 0 | 11 | 0 | 25.1482 |
| `Notification Cancelled` | 633 | 0 | 0 | 0 | 3980.4828 |
| `Notification on Hold` | 45 | 45 | 0 | 0 | None |
| `Notification Process Complete` | 20 | 0 | 0 | 0 | 6942.5749 |
| `Returned to MBC` | 19 | 19 | 0 | 0 | None |
| `Service Order Creation Pending` | 4 | 4 | 0 | 0 | None |
| `Service Ord. Execution Pending` | 2 | 2 | 0 | 0 | None |
| `Proceed without SO` | 1 | 1 | 0 | 0 | None |
| `Service Ord Data Entry Pending` | 1 | 1 | 0 | 0 | None |

## 5. Categorical Distributions (`train` vs `val`)

### `complaint_status` (`train`)

| Value | Count | % |
|---|---:|---:|
| `Notification Closed` | 738,467 | 99.5062% |
| `Notification Cancelled` | 3,480 | 0.4689% |
| `Notification Process Complete` | 124 | 0.0167% |
| `Notification on Hold` | 36 | 0.0049% |
| `Returned to MBC` | 17 | 0.0023% |
| `Service Order Creation Pending` | 4 | 0.0005% |
| `Proceed without SO` | 3 | 0.0004% |
| `Service Ord Data Entry Pending` | 1 | 0.0001% |

### `segment_rural_urban` (`train`)

| Value | Count | % |
|---|---:|---:|
| `RURAL` | 473,308 | 63.7768% |
| `URBAN` | 268,824 | 36.2232% |

### `source` (`train`)

| Value | Count | % |
|---|---:|---:|
| `Call Centre` | 491,676 | 66.2518% |
| `IVRS` | 96,132 | 12.9535% |
| `Mobile Application` | 65,465 | 8.8212% |
| `Fuse Call Centre` | 35,429 | 4.7739% |
| `Customer Care Centre` | 25,838 | 3.4816% |
| `Website` | 15,549 | 2.0952% |
| `Chat Bot` | 10,392 | 1.4003% |
| `Social Media` | 1,199 | 0.1616% |
| `E-Mail` | 432 | 0.0582% |
| `WhatsApp` | 20 | 0.0027% |

### `complaint_type` (`train`)

| Value | Count | % |
|---|---:|---:|
| `No Power Supply-Individual` | 380,939 | 51.3304% |
| `No Power Supply-Area` | 236,897 | 31.9211% |
| `Supply Issues` | 95,726 | 12.8988% |
| `Meter Management` | 21,347 | 2.8764% |
| `Billing Matters` | 5,264 | 0.7093% |
| `Emergency` | 1,437 | 0.1936% |
| `Meter Reading` | 522 | 0.0703% |

### `category` (`train`)

| Value | Count | % |
|---|---:|---:|
| `DOM_OTH` | 651,945 | 87.8476% |
| `LT_GENPRPS` | 70,920 | 9.5563% |
| `LT_PMP_AGR` | 5,093 | 0.6863% |
| `LT_ALD_AGR` | 3,851 | 0.5189% |
| `SIP<22KVA` | 2,985 | 0.4022% |
| `LT_SPBLPRS` | 2,600 | 0.3503% |
| `MIP<110KVA` | 1,143 | 0.154% |
| `HT_IND_M` | 872 | 0.1175% |
| `HTGNPR<110` | 631 | 0.085% |
| `BLKSUP_DOM` | 578 | 0.0779% |
| `DKJ` | 445 | 0.06% |
| `HT_ALD_AGR` | 311 | 0.0419% |
| `HTSPPBLPRS` | 170 | 0.0229% |
| `HT_IP_AGRI` | 164 | 0.0221% |
| `HT_PWWSP` | 103 | 0.0139% |
| `LT_PWWSPMP` | 79 | 0.0106% |
| `LT_AGR_IND` | 74 | 0.01% |
| `LT_PUB_LIT` | 62 | 0.0084% |
| `HTMLFT<110` | 33 | 0.0044% |
| `LTOWNC<110` | 30 | 0.004% |
| `HT_ALAG_IN` | 20 | 0.0027% |
| `LT_EV` | 12 | 0.0016% |
| `HT_LRG_IND` | 6 | 0.0008% |
| `HTGNPR>110` | 3 | 0.0004% |
| `LTGNPR>110` | 2 | 0.0003% |

### `office_that_resolved_it` (`train`)

| Value | Count | % |
|---|---:|---:|
| `Section Office` | 714,999 | 96.3439% |
| `Meter Management Group` | 21,347 | 2.8764% |
| `Billing Group` | 5,786 | 0.7796% |

### `(complaint_type, complaint_sub_type)` Pairs (`train`)

| `complaint_type` | `complaint_sub_type` | Count |
|---|---|---:|
| `No Power Supply-Individual` | `No Power Supply-Individual` | 380,939 |
| `No Power Supply-Area` | `No Power Supply-Area` | 236,897 |
| `Supply Issues` | `Low Voltage` | 64,270 |
| `Supply Issues` | `Voltage Fluctuation` | 29,334 |
| `Meter Management` | `Meter Faulty` | 17,480 |
| `Billing Matters` | `Bill Revision` | 5,205 |
| `Meter Management` | `Meter Burnt` | 3,867 |
| `Supply Issues` | `High Voltage` | 2,122 |
| `Emergency` | `Fire/Accident/Hospital Electricity Issue` | 1,437 |
| `Meter Reading` | `Wrong Reading` | 522 |
| `Billing Matters` | `Arrears wrong` | 59 |

## 6. Response-Time Rules Reference File Inspection

Rows: **23** | Columns: `description_of_complaint` (`VARCHAR`), `specified_period` (`VARCHAR`)

Key findings:
1. Row 0 is an embedded header row (`Description of Complaint`, `Specified Period`) inside the data table.
2. Rows 1, 4, 7, 10, 13, 14, 18, 21 are **section header rows** with `NULL` `specified_period` (e.g., `Normal Fuse-off in`, `Line Break down`, `Major Break - Down`, `Distribution Transformer failure`, `Quality of Power supply`, `Complaints about meter`, `Complaints about consumer ' s bills`).
3. Time units are explicitly mixed: `Hrs` / `hrs`, `days`, and `working days` (`30 working days` for burnt meter not attributable to consumer).
4. Rural vs Urban distinction exists explicitly for Normal Fuse-off (`6 Hrs` vs `24 Hrs`), Line Break down (`12 Hrs` vs `24 Hrs`), Major Break-Down (`24 Hrs` vs `48 Hrs`), and Distribution Transformer failure (`24 hrs` vs `48 Hrs`).
5. **Critical taxonomy mismatch:** The rules table uses OERC regulatory wording (`Normal Fuse-off in`, `Line Break down`, `Distribution Transformer failure`, `Voltage Beyond Prescribed Limit`, `Complaints about meter`, `Complaints about consumer ' s bills`), whereas `complaints.parquet` uses operational `complaint_type` / `complaint_sub_type` labels (`No Power Supply-Individual`, `No Power Supply-Area`, `Supply Issues`, `Meter Management`, `Billing Matters`, `Emergency`, `Meter Reading`). Moreover, some dataset types (`Emergency`, and sub-types like `Meter Faulty`, `Wrong Reading`, or multiple sub-types under `Supply Issues` / `No Power Supply-Area`) do **not** have a direct 1-to-1 unambiguous match in the raw 23-row OERC table without explicit, documented mapping decisions.

### Raw Rules Rows

| # | `description_of_complaint` | `specified_period` |
|---:|---|---|
| 0 | Description of Complaint | `Specified Period` |
| 1 | Normal Fuse-off in | `None` |
| 2 | Town/ Cities (within 6 hours) | `6 Hrs` |
| 3 | Rural ( within 24 hours) | `24 Hrs` |
| 4 | Line Break down | `None` |
| 5 | Town/ Cities (Within 12 hours) | `12 Hrs` |
| 6 | Rural ( within 24 hours) | `24 Hrs` |
| 7 | Major Break - Down | `None` |
| 8 | Town/ Cities ( within 24 hours) | `24 Hrs` |
| 9 | Rural (within 48 hours) | `48 Hrs` |
| 10 | Distribution Transformer failure | `None` |
| 11 | Town/ Cities (within 24 hours) | `24 hrs` |
| 12 | Rural (within 48 hours) | `48 Hrs` |
| 13 | Quality of Power supply | `None` |
| 14 | Voltage Beyond Prescribed Limit | `None` |
| 15 | Improve the voltage variation within 15 days of original complaint if no expansion / enhancement of network is involved | `15 days` |
| 16 | Resolve the complaint within 120 days, in case of upto 11 kv & | `120 days` |
| 17 | Resolve the complaint within 180 days, in case of upto 33 kv | `180 days` |
| 18 | Complaints about meter | `None` |
| 19 | No. of replacement of burnt meters (if cause not attributable to consumer)within 30 working  days of removal of the meter. | `30 working days` |
| 20 | No. of replacement of burnt meters in all other cases(Within 15 days of receiving the payment from consumers) | `15 days` |
| 21 | Complaints about consumer ' s bills | `None` |
| 22 | Resolve the complaint regarding electricity bills | `30 days` |
