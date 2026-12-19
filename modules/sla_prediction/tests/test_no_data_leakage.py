"""Tests ensuring zero future/outcome leakage and strict chronological ordering."""

from __future__ import annotations

import pandas as pd
import pytest

from modules.sla_prediction.src.data_preprocessing import (
    FORBIDDEN_OUTCOME_COLUMNS,
    validate_chronological_order,
)
from modules.sla_prediction.src.feature_engineering import (
    TabularFeatureTransformer,
    assert_no_leakage_columns,
)


def test_forbidden_outcome_columns_rejected() -> None:
    for col in FORBIDDEN_OUTCOME_COLUMNS:
        with pytest.raises(ValueError, match="Forbidden outcome/leakage"):
            assert_no_leakage_columns(["reg_hour", col])


def test_transformer_never_includes_outcome_columns() -> None:
    df = pd.DataFrame(
        {
            "complaint_id": ["C1", "C2"],
            "complaint_date": pd.to_datetime(["2025-04-01", "2025-04-02"]),
            "complaint_time": ["10:00:00", "14:00:00"],
            "source": ["Call Centre", "IVRS"],
            "circle_name": ["C1", "C1"],
            "division_name": ["D1", "D1"],
            "sub_division_name": ["SD1", "SD1"],
            "section_name": ["S1", "S1"],
            "segment_rural_urban": ["URBAN", "RURAL"],
            "category": ["DOM_OTH", "DOM_OTH"],
            "complaint_type": ["No Power Supply-Individual", "Billing Matters"],
            "complaint_sub_type": ["No Power Supply-Individual", "Bill Revision"],
            "complaint_status": ["Notification Closed", "Notification Closed"],
            "completion_by_date": pd.to_datetime(["2025-04-01", "2025-04-05"]),
            "completion_time": ["12:00:00", "12:00:00"],
            "office_that_resolved_it": ["Section Office", "Billing Group"],
            "actual_resolution_hours": [2.0, 70.0],
        }
    )
    tf = TabularFeatureTransformer(include_member1_categories=True)
    X = tf.fit_transform(df)
    assert X.shape[0] == 2
    assert set(tf.feature_names_ or []).isdisjoint(FORBIDDEN_OUTCOME_COLUMNS)


def test_chronological_validation_catches_overlap() -> None:
    tr = pd.DataFrame({"complaint_date": pd.to_datetime(["2025-04-01", "2025-12-05"])})
    va = pd.DataFrame({"complaint_date": pd.to_datetime(["2025-12-01", "2026-01-31"])})
    with pytest.raises(ValueError, match="Chronological leakage"):
        validate_chronological_order(tr, va)

