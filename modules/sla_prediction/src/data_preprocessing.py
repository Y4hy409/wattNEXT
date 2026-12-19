"""Leakage-safe dataset loading and chronological split preprocessing (Member 3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from modules.sla_prediction.src.completion_target import (
    TargetAuditSummary,
    build_completion_target,
)
from modules.sla_prediction.src.sla_rules import SLARuleEngine


FORBIDDEN_OUTCOME_COLUMNS = frozenset(
    {
        "complaint_status",
        "completion_by_date",
        "completion_time",
        "office_that_resolved_it",
        "completion_ts",
        "raw_resolution_hours",
        "actual_resolution_hours",
        "actual_sla_breach",
        "target_eligibility",
        "complaint_id",
    }
)


@dataclass
class PreparedDataset:
    df: pd.DataFrame
    target_audit: TargetAuditSummary
    split_name: str


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_parquet_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    con = duckdb.connect()
    return con.execute(f"SELECT * FROM '{path.as_posix()}'").fetchdf()


def clean_categorical_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            s = out[col].astype("string").str.strip()
            out[col] = s.fillna("UNKNOWN").replace("", "UNKNOWN")
    return out


def validate_chronological_order(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> None:
    """Ensure strict chronological separation: train < val < test."""
    tr_max = pd.to_datetime(train_df["complaint_date"]).max()
    va_min = pd.to_datetime(val_df["complaint_date"]).min()
    va_max = pd.to_datetime(val_df["complaint_date"]).max()
    if tr_max >= va_min:
        raise ValueError(
            f"Chronological leakage detected: train max ({tr_max}) >= val min ({va_min})"
        )
    if test_df is not None and not test_df.empty:
        te_min = pd.to_datetime(test_df["complaint_date"]).min()
        if va_max >= te_min:
            raise ValueError(
                f"Chronological leakage detected: val max ({va_max}) >= test min ({te_min})"
            )


def prepare_split(
    df: pd.DataFrame,
    split_name: str,
    rule_engine: SLARuleEngine | None = None,
    resolved_statuses: tuple[str, ...] = ("Notification Closed", "Notification Process Complete"),
    cancelled_statuses: tuple[str, ...] = ("Notification Cancelled",),
    min_valid_hours: float = 0.0,
    timezone: str = "Asia/Kolkata",
    type_col: str = "complaint_type",
    subtype_col: str = "complaint_sub_type",
) -> PreparedDataset:
    """Build targets, clean categoricals, attach SLA rules, and compute ground-truth breach label."""
    cat_cols = [
        "source",
        "circle_name",
        "division_name",
        "sub_division_name",
        "section_name",
        "segment_rural_urban",
        "category",
        type_col,
        subtype_col,
    ]
    cleaned = clean_categorical_columns(df, [c for c in cat_cols if c in df.columns])
    with_target, audit = build_completion_target(
        cleaned,
        resolved_statuses=resolved_statuses,
        cancelled_statuses=cancelled_statuses,
        min_valid_hours=min_valid_hours,
        timezone=timezone,
    )

    if rule_engine is not None and type_col in with_target.columns:
        sla_df = rule_engine.lookup_dataframe(
            with_target,
            type_col=type_col,
            subtype_col=subtype_col if subtype_col in with_target.columns else "complaint_sub_type",
            segment_col="segment_rural_urban",
        )
        for col in sla_df.columns:
            with_target[col] = sla_df[col]
        if "actual_resolution_hours" in with_target.columns:
            with_target["actual_sla_breach"] = rule_engine.compute_breach_label(
                with_target["actual_resolution_hours"],
                with_target["applicable_sla_hours"],
                with_target["sla_rule_match_status"],
            )

    return PreparedDataset(df=with_target, target_audit=audit, split_name=split_name)

