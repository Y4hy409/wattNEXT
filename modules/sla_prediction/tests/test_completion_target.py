"""Tests for completion-time target construction, negative durations, and pending complaints."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules.sla_prediction.src.completion_target import build_completion_target


def test_timestamp_to_duration_calculation() -> None:
    df = pd.DataFrame(
        {
            "complaint_id": ["C1", "C2"],
            "complaint_date": pd.to_datetime(["2025-04-01", "2025-04-01"]),
            "complaint_time": ["00:00:00", "22:30:00"],
            "complaint_status": ["Notification Closed", "Notification Closed"],
            "completion_by_date": pd.to_datetime(["2025-04-01", "2025-04-02"]),
            "completion_time": ["06:30:00", "01:30:00"],
        }
    )
    out, audit = build_completion_target(df)
    assert audit.valid_resolved_rows == 2
    assert np.isclose(out.loc[0, "actual_resolution_hours"], 6.5)
    assert np.isclose(out.loc[1, "actual_resolution_hours"], 3.0)


def test_negative_and_invalid_durations_excluded_explicitly() -> None:
    df = pd.DataFrame(
        {
            "complaint_id": ["C_NEG", "C_INV", "C_CANCEL"],
            "complaint_date": pd.to_datetime(["2025-04-02", "2025-04-02", "2025-04-02"]),
            "complaint_time": ["10:00:00", "10:00:00", "10:00:00"],
            "complaint_status": ["Notification Closed", "Notification Closed", "Notification Cancelled"],
            "completion_by_date": pd.to_datetime(["2025-04-02", pd.NaT, "2025-04-05"]),
            "completion_time": ["08:00:00", "12:00:00", "10:00:00"],
        }
    )
    out, audit = build_completion_target(df)
    assert audit.valid_resolved_rows == 0
    assert audit.excluded_negative_duration_rows == 1
    assert audit.excluded_invalid_timestamp_rows == 1
    assert audit.excluded_cancelled_rows == 1
    assert out["actual_resolution_hours"].isna().all()


def test_pending_complaints_never_assigned_zero_duration() -> None:
    df = pd.DataFrame(
        {
            "complaint_id": ["C_HOLD", "C_MBC"],
            "complaint_date": pd.to_datetime(["2025-05-01", "2025-05-02"]),
            "complaint_time": ["09:00:00", "11:00:00"],
            "complaint_status": ["Notification on Hold", "Returned to MBC"],
            "completion_by_date": pd.to_datetime([pd.NaT, pd.NaT]),
            "completion_time": ["00:00:00", "00:00:00"],
        }
    )
    out, audit = build_completion_target(df)
    assert audit.excluded_pending_or_open_rows == 2
    assert (out["target_eligibility"] == "EXCLUDED_PENDING_OR_UNRESOLVED").all()
    assert out["actual_resolution_hours"].isna().all()
    assert not (out["actual_resolution_hours"] == 0).any()

