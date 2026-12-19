"""Tests for SLA rule parsing, working-day protection, duplicate/conflict & rural/urban lookup."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from modules.sla_prediction.src.sla_rules import SLARuleEngine, parse_period_string


MODULE_DIR = Path(__file__).resolve().parents[1]
RULES_PARQUET = Path(r"e:\wattNEXT-main\drive-download-20261217T153106Z-1-001\reference\response_time_rules.parquet")
MAPPING_YAML = MODULE_DIR / "config" / "sla_mapping.yaml"


def test_working_day_rules_never_converted_to_24h_days() -> None:
    val, unit, is_wd, cal_hrs = parse_period_string("30 working days")
    assert val == 30.0
    assert unit == "working days"
    assert is_wd is True
    assert cal_hrs is None

    val_d, unit_d, is_wd_d, cal_hrs_d = parse_period_string("15 days")
    assert val_d == 15.0
    assert unit_d == "days"
    assert is_wd_d is False
    assert cal_hrs_d == 360.0


def test_missing_duplicate_and_conflicting_structured_rules() -> None:
    rules_df = pd.DataFrame(
        [
            {"complaint_type": "TypeA", "complaint_sub_type": "Sub1", "segment_rural_urban": "URBAN", "specified_period": "6 Hrs"},
            {"complaint_type": "TypeA", "complaint_sub_type": "Sub1", "segment_rural_urban": "URBAN", "specified_period": "6 Hrs"},
            {"complaint_type": "TypeA", "complaint_sub_type": "Sub1", "segment_rural_urban": "RURAL", "specified_period": "24 Hrs"},
            {"complaint_type": "TypeB", "complaint_sub_type": "Sub2", "segment_rural_urban": None, "specified_period": "15 days"},
            {"complaint_type": "TypeB", "complaint_sub_type": "Sub2", "segment_rural_urban": None, "specified_period": "120 days"},
            {"complaint_type": "TypeC", "complaint_sub_type": "Sub3", "segment_rural_urban": None, "specified_period": "30 working days"},
        ]
    )
    eng = SLARuleEngine.from_structured_rules(rules_df)
    assert len(eng.duplicate_warnings) == 1
    assert len(eng.conflict_warnings) == 1

    r_urban = eng.lookup("typea", "SUB1", "urban")
    assert r_urban.sla_rule_match_status == "matched"
    assert r_urban.applicable_sla_hours == 6.0

    r_rural = eng.lookup("TypeA", "Sub1", "RURAL")
    assert r_rural.sla_rule_match_status == "matched"
    assert r_rural.applicable_sla_hours == 24.0

    r_conflict = eng.lookup("TypeB", "Sub2", "URBAN")
    assert r_conflict.sla_rule_match_status == "ambiguous"
    assert r_conflict.applicable_sla_hours is None

    r_wd = eng.lookup("TypeC", "Sub3", "RURAL")
    assert r_wd.sla_rule_match_status == "matched"
    assert r_wd.applicable_sla_value == 30.0
    assert r_wd.applicable_sla_unit == "working days"
    assert r_wd.requires_working_calendar is True
    assert r_wd.applicable_sla_hours is None

    r_missing = eng.lookup("UnknownType", "UnknownSub", "URBAN")
    assert r_missing.sla_rule_match_status == "missing"
    assert r_missing.applicable_sla_value is None


def test_official_rules_file_rural_urban_and_ambiguous_handling() -> None:
    if not RULES_PARQUET.exists():
        return
    eng = SLARuleEngine.from_files(RULES_PARQUET, MAPPING_YAML)
    u = eng.lookup("No Power Supply-Individual", "No Power Supply-Individual", "URBAN")
    r = eng.lookup("No Power Supply-Individual", "No Power Supply-Individual", "RURAL")
    assert u.sla_rule_match_status == "matched" and u.applicable_sla_hours == 6.0
    assert r.sla_rule_match_status == "matched" and r.applicable_sla_hours == 24.0

    bill = eng.lookup("Billing Matters", "Bill Revision", "RURAL")
    assert bill.sla_rule_match_status == "matched" and bill.applicable_sla_hours == 720.0

    area = eng.lookup("No Power Supply-Area", "No Power Supply-Area", "URBAN")
    assert area.sla_rule_match_status == "ambiguous"
    assert area.applicable_sla_hours is None

