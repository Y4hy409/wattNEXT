"""Completion-time target construction & eligibility filtering (Member 3).

Inspects `complaint_date` + `complaint_time` and `completion_by_date` + `completion_time`,
computes `actual_resolution_hours`, excludes non-resolved / pending / negative-duration
records with explicit audit counts, and never assigns zero duration to pending complaints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_RESOLVED_STATUSES = (
    "Notification Closed",
    "Notification Process Complete",
)

DEFAULT_CANCELLED_STATUSES = ("Notification Cancelled",)


@dataclass(frozen=True)
class TargetAuditSummary:
    total_rows: int
    valid_resolved_rows: int
    excluded_cancelled_rows: int
    excluded_pending_or_open_rows: int
    excluded_invalid_timestamp_rows: int
    excluded_negative_duration_rows: int
    other_excluded_rows: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total_rows": self.total_rows,
            "valid_resolved_rows": self.valid_resolved_rows,
            "excluded_cancelled_rows": self.excluded_cancelled_rows,
            "excluded_pending_or_open_rows": self.excluded_pending_or_open_rows,
            "excluded_invalid_timestamp_rows": self.excluded_invalid_timestamp_rows,
            "excluded_negative_duration_rows": self.excluded_negative_duration_rows,
            "other_excluded_rows": self.other_excluded_rows,
        }


def _combine_date_and_time(
    date_series: pd.Series,
    time_series: pd.Series,
    timezone: str = "Asia/Kolkata",
) -> pd.Series:
    """Combine date column and HH:MM:SS string column into timezone-aware timestamps."""
    date_str = pd.to_datetime(date_series, errors="coerce").dt.strftime("%Y-%m-%d")
    time_str = time_series.astype("string").str.strip()
    valid_mask = date_str.notna() & time_str.notna() & (time_str != "") & (time_str != "<NA>")
    combined = pd.Series(pd.NaT, index=date_series.index, dtype="object")
    if valid_mask.any():
        combined.loc[valid_mask] = date_str.loc[valid_mask] + " " + time_str.loc[valid_mask]
    parsed = pd.to_datetime(combined, errors="coerce")
    if timezone:
        # Localize naive timestamps; treat ambiguous DST or nonexistent safely (IST has no DST)
        parsed = parsed.dt.tz_localize(timezone, nonexistent="NaT", ambiguous="NaT")
    return parsed


def build_completion_target(
    df: pd.DataFrame,
    resolved_statuses: tuple[str, ...] = DEFAULT_RESOLVED_STATUSES,
    cancelled_statuses: tuple[str, ...] = DEFAULT_CANCELLED_STATUSES,
    min_valid_hours: float = 0.0,
    timezone: str = "Asia/Kolkata",
) -> tuple[pd.DataFrame, TargetAuditSummary]:
    """Compute `registration_ts`, `completion_ts`, `actual_resolution_hours`, and `target_eligibility`.

    Pending / unresolved complaints NEVER receive `actual_resolution_hours = 0.0`; their
    target remains `NaN` and their `target_eligibility` is explicitly recorded.
    """
    out = df.copy()
    out["registration_ts"] = _combine_date_and_time(
        out["complaint_date"], out["complaint_time"], timezone=timezone
    )

    has_completion = (
        "completion_by_date" in out.columns
        and "completion_time" in out.columns
        and "complaint_status" in out.columns
    )
    if not has_completion:
        out["completion_ts"] = pd.NaT
        out["actual_resolution_hours"] = np.nan
        out["target_eligibility"] = "INFERENCE_NO_OUTCOME"
        summary = TargetAuditSummary(
            total_rows=len(out),
            valid_resolved_rows=0,
            excluded_cancelled_rows=0,
            excluded_pending_or_open_rows=0,
            excluded_invalid_timestamp_rows=0,
            excluded_negative_duration_rows=0,
            other_excluded_rows=len(out),
        )
        return out, summary

    out["completion_ts"] = _combine_date_and_time(
        out["completion_by_date"], out["completion_time"], timezone=timezone
    )
    raw_hours = (out["completion_ts"] - out["registration_ts"]).dt.total_seconds() / 3600.0

    status = out["complaint_status"].astype("string").str.strip()
    is_resolved_status = status.isin(resolved_statuses)
    is_cancelled_status = status.isin(cancelled_statuses)
    is_valid_ts = out["registration_ts"].notna() & out["completion_ts"].notna()
    is_non_negative = raw_hours.notna() & (raw_hours >= min_valid_hours)

    eligibility = pd.Series("EXCLUDED_OTHER", index=out.index, dtype="object")
    # Priority order for clear audit reasons
    eligibility.loc[~is_resolved_status & ~is_cancelled_status] = "EXCLUDED_PENDING_OR_UNRESOLVED"
    eligibility.loc[is_cancelled_status] = "EXCLUDED_CANCELLED"
    eligibility.loc[is_resolved_status & ~is_valid_ts] = "EXCLUDED_INVALID_TIMESTAMP"
    eligibility.loc[is_resolved_status & is_valid_ts & ~is_non_negative] = "EXCLUDED_NEGATIVE_DURATION"
    eligibility.loc[is_resolved_status & is_valid_ts & is_non_negative] = "VALID_RESOLVED"

    out["raw_resolution_hours"] = raw_hours
    out["actual_resolution_hours"] = np.where(eligibility == "VALID_RESOLVED", raw_hours, np.nan)
    out["target_eligibility"] = eligibility

    counts = eligibility.value_counts().to_dict()
    summary = TargetAuditSummary(
        total_rows=len(out),
        valid_resolved_rows=int(counts.get("VALID_RESOLVED", 0)),
        excluded_cancelled_rows=int(counts.get("EXCLUDED_CANCELLED", 0)),
        excluded_pending_or_open_rows=int(counts.get("EXCLUDED_PENDING_OR_UNRESOLVED", 0)),
        excluded_invalid_timestamp_rows=int(counts.get("EXCLUDED_INVALID_TIMESTAMP", 0)),
        excluded_negative_duration_rows=int(counts.get("EXCLUDED_NEGATIVE_DURATION", 0)),
        other_excluded_rows=int(counts.get("EXCLUDED_OTHER", 0)),
    )
    return out, summary


def summarize_exclusions(summary: TargetAuditSummary) -> dict[str, Any]:
    """Return human-readable breakdown of excluded rows."""
    d = summary.to_dict()
    total = max(d["total_rows"], 1)
    d["valid_pct"] = round(100.0 * d["valid_resolved_rows"] / total, 4)
    return d

