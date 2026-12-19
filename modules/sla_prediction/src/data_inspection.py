"""Member 3 Phase 1: Comprehensive dataset & SLA rules inspection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import duckdb


DEFAULT_DATA_DIR = Path(
    os.getenv(
        "STATEMENT_6_DIR",
        r"e:\wattNEXT-main\drive-download-20261217T153106Z-1-001",
    )
)


def _discover_files(data_dir: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for p in sorted(data_dir.rglob("*")):
        if p.is_file():
            files.append(
                {
                    "relative_path": p.relative_to(data_dir).as_posix(),
                    "suffix": p.suffix.lower(),
                    "size_bytes": p.stat().st_size,
                }
            )
    return files


def _inspect_parquet_table(con: duckdb.DuckDBPyConnection, path: Path) -> dict[str, Any]:
    p_str = path.as_posix()
    row_count = con.execute(f"SELECT COUNT(*) FROM '{p_str}'").fetchone()[0]
    schema_rows = con.execute(f"DESCRIBE SELECT * FROM '{p_str}'").fetchall()
    columns = [{"name": r[0], "type": r[1]} for r in schema_rows]

    missing: dict[str, dict[str, Any]] = {}
    for col in columns:
        cname = col["name"]
        null_cnt = con.execute(
            f'SELECT COUNT(*) FROM \'{p_str}\' WHERE "{cname}" IS NULL'
        ).fetchone()[0]
        empty_cnt = 0
        if "VARCHAR" in col["type"].upper():
            empty_cnt = con.execute(
                f'SELECT COUNT(*) FROM \'{p_str}\' WHERE TRIM("{cname}") = \'\''
            ).fetchone()[0]
        missing[cname] = {
            "null_count": int(null_cnt),
            "null_pct": round(100.0 * null_cnt / row_count, 4) if row_count else 0.0,
            "empty_string_count": int(empty_cnt),
        }

    dup_id_rows = con.execute(
        f"""
        SELECT COUNT(*) - COUNT(DISTINCT complaint_id), COUNT(DISTINCT complaint_id)
        FROM '{p_str}'
        """
    ).fetchone() if any(c["name"] == "complaint_id" for c in columns) else (None, None)

    result: dict[str, Any] = {
        "row_count": int(row_count),
        "column_count": len(columns),
        "columns": columns,
        "missing": missing,
        "duplicate_complaint_id_count": int(dup_id_rows[0]) if dup_id_rows[0] is not None else None,
        "distinct_complaint_id_count": int(dup_id_rows[1]) if dup_id_rows[1] is not None else None,
    }

    col_names = {c["name"] for c in columns}
    if "complaint_date" in col_names and "complaint_time" in col_names:
        date_stats = con.execute(
            f"""
            SELECT
                MIN(complaint_date),
                MAX(complaint_date),
                COUNT(*) FILTER (
                    WHERE TRY_CAST(STRFTIME(complaint_date, '%Y-%m-%d') || ' ' || complaint_time AS TIMESTAMP) IS NULL
                ) AS invalid_reg_ts
            FROM '{p_str}'
            """
        ).fetchone()
        result["date_range"] = {
            "min_complaint_date": str(date_stats[0]),
            "max_complaint_date": str(date_stats[1]),
            "invalid_registration_timestamp_count": int(date_stats[2]),
        }

    freq_cols = [
        "complaint_status",
        "source",
        "segment_rural_urban",
        "complaint_type",
        "complaint_sub_type",
        "category",
        "office_that_resolved_it",
    ]
    frequencies: dict[str, list[dict[str, Any]]] = {}
    for fc in freq_cols:
        if fc in col_names:
            rows = con.execute(
                f"""
                SELECT "{fc}", COUNT(*) AS cnt
                FROM '{p_str}'
                GROUP BY "{fc}"
                ORDER BY cnt DESC, "{fc}" ASC
                """
            ).fetchall()
            frequencies[fc] = [
                {
                    "value": str(r[0]) if r[0] is not None else None,
                    "count": int(r[1]),
                    "pct": round(100.0 * r[1] / row_count, 4) if row_count else 0.0,
                }
                for r in rows
            ]
    result["frequencies"] = frequencies

    if {"circle_name", "division_name", "sub_division_name", "section_name"}.issubset(col_names):
        geo_counts = con.execute(
            f"""
            SELECT
                COUNT(DISTINCT circle_name),
                COUNT(DISTINCT division_name),
                COUNT(DISTINCT sub_division_name),
                COUNT(DISTINCT section_name)
            FROM '{p_str}'
            """
        ).fetchone()
        result["geography_distinct_counts"] = {
            "circles": int(geo_counts[0]),
            "divisions": int(geo_counts[1]),
            "sub_divisions": int(geo_counts[2]),
            "sections": int(geo_counts[3]),
        }

    if {"completion_by_date", "completion_time", "complaint_date", "complaint_time"}.issubset(col_names):
        examples = con.execute(
            f"""
            SELECT
                complaint_id,
                complaint_date,
                complaint_time,
                complaint_status,
                completion_by_date,
                completion_time
            FROM '{p_str}'
            LIMIT 5
            """
        ).fetchall()
        result["completion_examples"] = [
            {
                "complaint_id": r[0],
                "complaint_date": str(r[1]),
                "complaint_time": r[2],
                "complaint_status": r[3],
                "completion_by_date": str(r[4]),
                "completion_time": r[5],
            }
            for r in examples
        ]

        dur_stats = con.execute(
            f"""
            WITH parsed AS (
                SELECT
                    complaint_status,
                    TRY_CAST(STRFTIME(complaint_date, '%Y-%m-%d') || ' ' || complaint_time AS TIMESTAMP) AS reg_ts,
                    TRY_CAST(STRFTIME(completion_by_date, '%Y-%m-%d') || ' ' || completion_time AS TIMESTAMP) AS comp_ts
                FROM '{p_str}'
            ),
            dur AS (
                SELECT
                    complaint_status,
                    reg_ts,
                    comp_ts,
                    EXTRACT(EPOCH FROM (comp_ts - reg_ts)) / 3600.0 AS hours
                FROM parsed
            )
            SELECT
                COUNT(*) AS total_rows,
                COUNT(*) FILTER (WHERE comp_ts IS NULL OR reg_ts IS NULL) AS invalid_ts_rows,
                COUNT(*) FILTER (WHERE hours < 0) AS negative_duration_rows,
                COUNT(*) FILTER (WHERE hours = 0) AS zero_duration_rows,
                COUNT(*) FILTER (WHERE hours > 0) AS positive_duration_rows,
                MIN(hours) AS min_hours,
                QUANTILE_CONT(hours, 0.25) AS p25_hours,
                MEDIAN(hours) AS median_hours,
                AVG(hours) AS mean_hours,
                QUANTILE_CONT(hours, 0.75) AS p75_hours,
                QUANTILE_CONT(hours, 0.95) AS p95_hours,
                MAX(hours) AS max_hours
            FROM dur
            """
        ).fetchone()
        result["completion_duration_hours_summary"] = {
            "total_rows": int(dur_stats[0]),
            "invalid_ts_rows": int(dur_stats[1]),
            "negative_duration_rows": int(dur_stats[2]),
            "zero_duration_rows": int(dur_stats[3]),
            "positive_duration_rows": int(dur_stats[4]),
            "min_hours": round(float(dur_stats[5]), 4) if dur_stats[5] is not None else None,
            "p25_hours": round(float(dur_stats[6]), 4) if dur_stats[6] is not None else None,
            "median_hours": round(float(dur_stats[7]), 4) if dur_stats[7] is not None else None,
            "mean_hours": round(float(dur_stats[8]), 4) if dur_stats[8] is not None else None,
            "p75_hours": round(float(dur_stats[9]), 4) if dur_stats[9] is not None else None,
            "p95_hours": round(float(dur_stats[10]), 4) if dur_stats[10] is not None else None,
            "max_hours": round(float(dur_stats[11]), 4) if dur_stats[11] is not None else None,
        }

        status_dur = con.execute(
            f"""
            WITH dur AS (
                SELECT
                    complaint_status,
                    EXTRACT(EPOCH FROM (
                        TRY_CAST(STRFTIME(completion_by_date, '%Y-%m-%d') || ' ' || completion_time AS TIMESTAMP)
                        - TRY_CAST(STRFTIME(complaint_date, '%Y-%m-%d') || ' ' || complaint_time AS TIMESTAMP)
                    )) / 3600.0 AS hours
                FROM '{p_str}'
            )
            SELECT
                complaint_status,
                COUNT(*) AS n,
                COUNT(*) FILTER (WHERE hours IS NULL) AS null_dur,
                COUNT(*) FILTER (WHERE hours < 0) AS neg_dur,
                COUNT(*) FILTER (WHERE hours = 0) AS zero_dur,
                MEDIAN(hours) AS median_hours
            FROM dur
            GROUP BY complaint_status
            ORDER BY n DESC
            """
        ).fetchall()
        result["duration_by_status"] = [
            {
                "status": r[0],
                "count": int(r[1]),
                "null_duration": int(r[2]),
                "negative_duration": int(r[3]),
                "zero_duration": int(r[4]),
                "median_hours": round(float(r[5]), 4) if r[5] is not None else None,
            }
            for r in status_dur
        ]

        type_pairs = con.execute(
            f"""
            SELECT complaint_type, complaint_sub_type, COUNT(*) AS cnt
            FROM '{p_str}'
            GROUP BY complaint_type, complaint_sub_type
            ORDER BY cnt DESC
            """
        ).fetchall()
        result["type_subtype_pairs"] = [
            {"complaint_type": r[0], "complaint_sub_type": r[1], "count": int(r[2])}
            for r in type_pairs
        ]

    return result


def inspect_all(data_dir: Path) -> dict[str, Any]:
    con = duckdb.connect()
    train_pq = data_dir / "train" / "complaints.parquet"
    val_pq = data_dir / "val" / "complaints.parquet"
    test_pq = data_dir / "test" / "complaints.parquet"
    rules_pq = data_dir / "reference" / "response_time_rules.parquet"

    report: dict[str, Any] = {
        "data_dir": str(data_dir),
        "files_discovered": _discover_files(data_dir),
        "splits": {},
        "rules_table": {},
        "cross_split_checks": {},
    }

    for split_name, pq_path in [("train", train_pq), ("val", val_pq), ("test", test_pq)]:
        if pq_path.exists():
            report["splits"][split_name] = _inspect_parquet_table(con, pq_path)

    if rules_pq.exists():
        p_str = rules_pq.as_posix()
        schema_rows = con.execute(f"DESCRIBE SELECT * FROM '{p_str}'").fetchall()
        rows = con.execute(f"SELECT * FROM '{p_str}'").fetchall()
        report["rules_table"] = {
            "row_count": len(rows),
            "columns": [{"name": r[0], "type": r[1]} for r in schema_rows],
            "rows": [
                {"row_index": i, "description_of_complaint": r[0], "specified_period": r[1]}
                for i, r in enumerate(rows)
            ],
        }

    # Cross-split checks
    if train_pq.exists() and val_pq.exists() and test_pq.exists():
        train_cols = report["splits"]["train"]["columns"]
        val_cols = report["splits"]["val"]["columns"]
        test_cols = report["splits"]["test"]["columns"]

        overlap_tv = con.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT complaint_id FROM '{train_pq.as_posix()}'
                INTERSECT
                SELECT complaint_id FROM '{val_pq.as_posix()}'
            )
            """
        ).fetchone()[0]
        overlap_vt = con.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT complaint_id FROM '{val_pq.as_posix()}'
                INTERSECT
                SELECT complaint_id FROM '{test_pq.as_posix()}'
            )
            """
        ).fetchone()[0]
        overlap_tt = con.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT complaint_id FROM '{train_pq.as_posix()}'
                INTERSECT
                SELECT complaint_id FROM '{test_pq.as_posix()}'
            )
            """
        ).fetchone()[0]

        train_col_names = [c["name"] for c in train_cols]
        test_col_names = {c["name"] for c in test_cols}
        withheld_in_test = [c for c in train_col_names if c not in test_col_names]

        # Check unseen categorical values in val vs train and test vs train
        unseen_checks: dict[str, Any] = {}
        for col in [
            "source",
            "circle_name",
            "division_name",
            "sub_division_name",
            "section_name",
            "segment_rural_urban",
            "category",
        ]:
            unseen_val = con.execute(
                f"""
                SELECT COUNT(DISTINCT v."{col}")
                FROM '{val_pq.as_posix()}' v
                LEFT JOIN (SELECT DISTINCT "{col}" AS k FROM '{train_pq.as_posix()}') t
                  ON v."{col}" = t.k
                WHERE t.k IS NULL
                """
            ).fetchone()[0]
            unseen_test = con.execute(
                f"""
                SELECT COUNT(DISTINCT te."{col}")
                FROM '{test_pq.as_posix()}' te
                LEFT JOIN (SELECT DISTINCT "{col}" AS k FROM '{train_pq.as_posix()}') t
                  ON te."{col}" = t.k
                WHERE t.k IS NULL
                """
            ).fetchone()[0]
            unseen_checks[col] = {
                "unseen_in_val": int(unseen_val),
                "unseen_in_test": int(unseen_test),
            }

        report["cross_split_checks"] = {
            "train_val_schema_exact_match": train_cols == val_cols,
            "withheld_in_test": withheld_in_test,
            "duplicate_ids_train_val": int(overlap_tv),
            "duplicate_ids_val_test": int(overlap_vt),
            "duplicate_ids_train_test": int(overlap_tt),
            "unseen_categories": unseen_checks,
        }

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Member 3 Data Inspection Report (`statement_6`)",
        "",
        f"Source directory: `{report['data_dir']}`",
        "",
        "## 1. Files Discovered",
        "",
        "| Relative Path | Format | Size (bytes) |",
        "|---|---|---:|",
    ]
    for f in report["files_discovered"]:
        lines.append(f"| `{f['relative_path']}` | `{f['suffix']}` | {f['size_bytes']:,} |")

    lines.extend(["", "## 2. Dataset Dimensions, Schemas & Date Ranges", ""])
    for split, info in report["splits"].items():
        dr = info.get("date_range", {})
        lines.append(
            f"- **{split}**: **{info['row_count']:,} rows**, **{info['column_count']} columns**, "
            f"date range `{dr.get('min_complaint_date')}` to `{dr.get('max_complaint_date')}`, "
            f"duplicate IDs = {info['duplicate_complaint_id_count']}, "
            f"invalid registration timestamps = {dr.get('invalid_registration_timestamp_count')}"
        )

    lines.extend([
        "",
        "### Schema & Missing Values (`train` vs `val` vs `test`)",
        "",
        "| Column | Type | Train Null % | Val Null % | Test Null % | Available at Inference? |",
        "|---|---|---:|---:|---:|---|",
    ])
    train_cols = report["splits"]["train"]["columns"]
    withheld = set(report["cross_split_checks"].get("withheld_in_test", []))
    for col in train_cols:
        cname = col["name"]
        ctype = col["type"]
        tr_pct = report["splits"]["train"]["missing"][cname]["null_pct"]
        va_pct = report["splits"]["val"]["missing"][cname]["null_pct"]
        te_missing = report["splits"]["test"]["missing"].get(cname)
        te_str = f"{te_missing['null_pct']}%" if te_missing is not None else "WITHHELD"
        avail = "NO (withheld target/outcome)" if cname in withheld else "YES"
        lines.append(f"| `{cname}` | `{ctype}` | {tr_pct}% | {va_pct}% | {te_str} | {avail} |")

    lines.extend([
        "",
        "## 3. Cross-Split Integrity Checks",
        "",
        f"- **Train & Val schema exact match:** `{report['cross_split_checks']['train_val_schema_exact_match']}`",
        f"- **Fields withheld in `test`:** {', '.join(f'`{c}`' for c in report['cross_split_checks']['withheld_in_test'])}",
        f"- **Cross-period duplicate complaint IDs:** train∩val={report['cross_split_checks']['duplicate_ids_train_val']}, "
        f"val∩test={report['cross_split_checks']['duplicate_ids_val_test']}, "
        f"train∩test={report['cross_split_checks']['duplicate_ids_train_test']}",
        "",
        "### Unseen Categories vs `train`",
        "",
        "| Column | Unseen in `val` | Unseen in `test` |",
        "|---|---:|---:|",
    ])
    for col, u in report["cross_split_checks"]["unseen_categories"].items():
        lines.append(f"| `{col}` | {u['unseen_in_val']} | {u['unseen_in_test']} |")

    lines.extend([
        "",
        "## 4. Critical `completion_time` & Resolution Duration Check",
        "",
        "Inspection of `train` and `val` confirms:",
        "- `completion_by_date` is a `TIMESTAMP` (date component, midnight `00:00:00`) and `completion_time` is a `VARCHAR` (`HH:MM:SS`) representing the **actual completion clock time** in IST — NOT a pre-calculated duration.",
        "- `complaint_date` + `complaint_time` similarly give the registration timestamp in IST.",
        "- Therefore, actual resolution duration must be calculated as:",
        "  `actual_resolution_hours = (completion_timestamp - registration_timestamp) in seconds / 3600.0`",
        "",
        "### Sample Records (`train`)",
        "",
        "| `complaint_id` | `complaint_date` | `complaint_time` | `complaint_status` | `completion_by_date` | `completion_time` |",
        "|---|---|---|---|---|---|",
    ])
    for ex in report["splits"]["train"].get("completion_examples", []):
        lines.append(
            f"| `{ex['complaint_id']}` | `{ex['complaint_date']}` | `{ex['complaint_time']}` | "
            f"`{ex['complaint_status']}` | `{ex['completion_by_date']}` | `{ex['completion_time']}` |"
        )

    for split in ["train", "val"]:
        s = report["splits"][split]["completion_duration_hours_summary"]
        lines.extend([
            "",
            f"### Duration Summary (`{split}`)",
            "",
            f"- Total rows: **{s['total_rows']:,}** | Invalid timestamps: **{s['invalid_ts_rows']}** | "
            f"Negative durations: **{s['negative_duration_rows']}** | Zero durations: **{s['zero_duration_rows']}** | "
            f"Positive durations: **{s['positive_duration_rows']:,}**",
            f"- Min: `{s['min_hours']}` hrs | P25: `{s['p25_hours']}` hrs | Median: `{s['median_hours']}` hrs | "
            f"Mean: `{s['mean_hours']}` hrs | P75: `{s['p75_hours']}` hrs | P95: `{s['p95_hours']}` hrs | Max: `{s['max_hours']}` hrs",
            "",
            "| Status | Count | Null Dur | Neg Dur | Zero Dur | Median (hrs) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for row in report["splits"][split]["duration_by_status"]:
            lines.append(
                f"| `{row['status']}` | {row['count']:,} | {row['null_duration']} | "
                f"{row['negative_duration']} | {row['zero_duration']} | {row['median_hours']} |"
            )

    lines.extend(["", "## 5. Categorical Distributions (`train` vs `val`)", ""])
    for col in ["complaint_status", "segment_rural_urban", "source", "complaint_type", "category", "office_that_resolved_it"]:
        lines.append(f"### `{col}` (`train`)")
        lines.append("")
        lines.append("| Value | Count | % |")
        lines.append("|---|---:|---:|")
        for item in report["splits"]["train"]["frequencies"].get(col, []):
            lines.append(f"| `{item['value']}` | {item['count']:,} | {item['pct']}% |")
        lines.append("")

    lines.extend(["### `(complaint_type, complaint_sub_type)` Pairs (`train`)", ""])
    lines.append("| `complaint_type` | `complaint_sub_type` | Count |")
    lines.append("|---|---|---:|")
    for p in report["splits"]["train"].get("type_subtype_pairs", []):
        lines.append(f"| `{p['complaint_type']}` | `{p['complaint_sub_type']}` | {p['count']:,} |")

    lines.extend([
        "",
        "## 6. Response-Time Rules Reference File Inspection",
        "",
        f"Rows: **{report['rules_table'].get('row_count', 0)}** | Columns: "
        + ", ".join(f"`{c['name']}` (`{c['type']}`)" for c in report["rules_table"].get("columns", [])),
        "",
        "Key findings:",
        "1. Row 0 is an embedded header row (`Description of Complaint`, `Specified Period`) inside the data table.",
        "2. Rows 1, 4, 7, 10, 13, 14, 18, 21 are **section header rows** with `NULL` `specified_period` (e.g., `Normal Fuse-off in`, `Line Break down`, `Major Break - Down`, `Distribution Transformer failure`, `Quality of Power supply`, `Complaints about meter`, `Complaints about consumer ' s bills`).",
        "3. Time units are explicitly mixed: `Hrs` / `hrs`, `days`, and `working days` (`30 working days` for burnt meter not attributable to consumer).",
        "4. Rural vs Urban distinction exists explicitly for Normal Fuse-off (`6 Hrs` vs `24 Hrs`), Line Break down (`12 Hrs` vs `24 Hrs`), Major Break-Down (`24 Hrs` vs `48 Hrs`), and Distribution Transformer failure (`24 hrs` vs `48 Hrs`).",
        "5. **Critical taxonomy mismatch:** The rules table uses OERC regulatory wording (`Normal Fuse-off in`, `Line Break down`, `Distribution Transformer failure`, `Voltage Beyond Prescribed Limit`, `Complaints about meter`, `Complaints about consumer ' s bills`), whereas `complaints.parquet` uses operational `complaint_type` / `complaint_sub_type` labels (`No Power Supply-Individual`, `No Power Supply-Area`, `Supply Issues`, `Meter Management`, `Billing Matters`, `Emergency`, `Meter Reading`). Moreover, some dataset types (`Emergency`, and sub-types like `Meter Faulty`, `Wrong Reading`, or multiple sub-types under `Supply Issues` / `No Power Supply-Area`) do **not** have a direct 1-to-1 unambiguous match in the raw 23-row OERC table without explicit, documented mapping decisions.",
        "",
        "### Raw Rules Rows",
        "",
        "| # | `description_of_complaint` | `specified_period` |",
        "|---:|---|---|",
    ])
    for r in report["rules_table"].get("rows", []):
        lines.append(f"| {r['row_index']} | {r['description_of_complaint']} | `{r['specified_period']}` |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect statement_6 datasets for Member 3.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = inspect_all(args.data_dir)
    json_path = args.out_dir / "data_inspection_summary.json"
    md_path = args.out_dir / "data_inspection_report.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()

