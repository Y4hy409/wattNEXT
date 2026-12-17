"""Reference data seeder for WattNEXT.

Loads synthetic development fixtures by default (safe for public repos),
or optionally reads local `statement_6/` reference & jurisdiction tables
when `STATEMENT_6_DIR` is provided on a team member's local machine.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


SYNTHETIC_REF_PATH = Path(__file__).resolve().parents[1] / "data" / "synthetic_samples" / "synthetic_reference.json"


def load_reference_bundle(statement_6_dir: str | None = None) -> dict[str, Any]:
    """Return synthetic reference bundle, optionally enriched with local statement_6 hierarchy."""
    with SYNTHETIC_REF_PATH.open("r", encoding="utf-8") as f:
        bundle = json.load(f)

    s6_path = Path(statement_6_dir) if statement_6_dir else None
    if s6_path and (s6_path / "train" / "complaints.parquet").exists():
        try:
            import duckdb

            con = duckdb.connect()
            rows = con.execute(
                f"""
                SELECT DISTINCT
                    circle_name,
                    division_name,
                    sub_division_name,
                    section_name,
                    segment_rural_urban
                FROM '{(s6_path / "train" / "complaints.parquet").as_posix()}'
                ORDER BY 1, 2, 3, 4
                """
            ).fetchall()
            bundle["jurisdictions"] = [
                {
                    "discom": "TPCODL",
                    "circle_name": r[0],
                    "division_name": r[1],
                    "sub_division_name": r[2],
                    "section_name": r[3],
                    "segment_rural_urban": r[4],
                    "reference_version": "statement_6-local",
                }
                for r in rows
            ]
        except Exception as exc:  # pragma: no cover - optional local enrichment
            bundle["local_enrichment_warning"] = str(exc)

    return bundle


def seed_sqlite(db_path: str, statement_6_dir: str | None = None) -> dict[str, int]:
    """Seed the local SQLite database used for zero-config development."""
    import sqlite3

    bundle = load_reference_bundle(statement_6_dir)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    j_count = 0
    for item in bundle.get("jurisdictions", []):
        cur.execute(
            """
            INSERT OR IGNORE INTO jurisdiction_hierarchy
            (discom, circle_name, division_name, sub_division_name, section_name, segment_rural_urban, reference_version)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.get("discom", "TPCODL"),
                item["circle_name"],
                item["division_name"],
                item["sub_division_name"],
                item["section_name"],
                item.get("segment_rural_urban", "URBAN"),
                item.get("reference_version", "synthetic-v1"),
            ),
        )
        j_count += cur.rowcount

    r_count = 0
    for rule in bundle.get("sla_rules", []):
        cur.execute(
            """
            INSERT OR IGNORE INTO sla_rules
            (rule_id, complaint_type, complaint_sub_type, segment_rural_urban, description_of_complaint, specified_period, sla_hours, rule_reference)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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
        r_count += cur.rowcount

    conn.commit()
    conn.close()
    return {"jurisdictions_inserted": j_count, "sla_rules_inserted": r_count}


if __name__ == "__main__":
    s6_env = os.getenv("STATEMENT_6_DIR")
    target_db = os.getenv("WATTNEXT_SQLITE_PATH", "wattnext_dev.db")
    print(f"Seeding reference data into {target_db} (STATEMENT_6_DIR={s6_env!r})...")
    result = load_reference_bundle(s6_env)
    print(
        f"Loaded {len(result.get('jurisdictions', []))} jurisdiction rows and "
        f"{len(result.get('sla_rules', []))} SLA rules."
    )
