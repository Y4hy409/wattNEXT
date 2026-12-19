"""Tests for hidden-test inference without withheld fields and output schema compliance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules.sla_prediction.src.escalation import EscalationPolicy
from modules.sla_prediction.src.prediction_pipeline import (
    REQUIRED_OUTPUT_COLUMNS,
    predict_member3,
)
from modules.sla_prediction.src.resolution_model import TreeResolutionRegressor
from modules.sla_prediction.src.risk_scoring import RiskThresholds
from modules.sla_prediction.src.sla_breach_model import TreeBreachClassifier
from modules.sla_prediction.src.sla_rules import SLARuleEngine


def _make_synthetic_bundle_and_rules():
    rng = np.random.default_rng(42)
    n = 60
    train_df = pd.DataFrame(
        {
            "complaint_id": [f"C{i:04d}" for i in range(n)],
            "complaint_date": pd.to_datetime(["2025-04-01"] * n),
            "complaint_time": [f"{i % 24:02d}:15:00" for i in range(n)],
            "source": rng.choice(["Call Centre", "IVRS"], size=n),
            "circle_name": ["Circle1"] * n,
            "division_name": ["Div1"] * n,
            "sub_division_name": ["SubDiv1"] * n,
            "section_name": rng.choice(["Sec1", "Sec2"], size=n),
            "segment_rural_urban": rng.choice(["URBAN", "RURAL"], size=n),
            "category": ["DOM_OTH"] * n,
            "complaint_type": rng.choice(["No Power Supply-Individual", "Meter Management"], size=n),
            "complaint_sub_type": ["No Power Supply-Individual"] * n,
            "applicable_sla_hours": rng.choice([6.0, 24.0], size=n),
        }
    )
    y_hrs = rng.uniform(1.0, 40.0, size=n)
    y_cls = (y_hrs > train_df["applicable_sla_hours"]).astype(int).to_numpy()

    reg = TreeResolutionRegressor("hgbr_mae", include_member1_categories=True, random_seed=42).fit(train_df, y_hrs)
    intake_reg = TreeResolutionRegressor("hgbr_mae", include_member1_categories=False, random_seed=42).fit(train_df, y_hrs)
    clf = TreeBreachClassifier("hgbc", random_seed=42, calibrate=False).fit(train_df, y_cls)

    rules_df = pd.DataFrame(
        [
            {"complaint_type": "No Power Supply-Individual", "complaint_sub_type": "No Power Supply-Individual", "segment_rural_urban": "URBAN", "specified_period": "6 Hrs"},
            {"complaint_type": "No Power Supply-Individual", "complaint_sub_type": "No Power Supply-Individual", "segment_rural_urban": "RURAL", "specified_period": "24 Hrs"},
        ]
    )
    engine = SLARuleEngine.from_structured_rules(rules_df)
    bundle = {
        "model_version": "test-v1",
        "regression_model": reg,
        "intake_only_regression_model": intake_reg,
        "breach_classifier": clf,
        "risk_thresholds": RiskThresholds(),
        "escalation_policy": EscalationPolicy(),
    }
    return bundle, engine


def test_hidden_test_pipeline_works_without_withheld_fields_and_preserves_ids() -> None:
    bundle, engine = _make_synthetic_bundle_and_rules()
    test_intake = pd.DataFrame(
        {
            "complaint_id": ["T001", "T002", "T003"],
            "complaint_date": pd.to_datetime(["2026-02-01", "2026-02-01", "2026-02-02"]),
            "complaint_time": ["08:00:00", "14:00:00", "20:00:00"],
            "source": ["Call Centre", "IVRS", "Mobile Application"],
            "circle_name": ["Circle1", "Circle1", "Circle1"],
            "division_name": ["Div1", "Div1", "Div1"],
            "sub_division_name": ["SubDiv1", "SubDiv1", "SubDiv1"],
            "section_name": ["Sec1", "Sec2", "Sec1"],
            "segment_rural_urban": ["URBAN", "RURAL", "URBAN"],
            "category": ["DOM_OTH", "DOM_OTH", "DOM_OTH"],
        }
    )
    m1_preds = pd.DataFrame(
        {
            "complaint_id": ["T001", "T002", "T003"],
            "predicted_complaint_type": ["No Power Supply-Individual", "No Power Supply-Individual", "Unknown Cat"],
            "predicted_complaint_subtype": ["No Power Supply-Individual", "No Power Supply-Individual", "Unknown Sub"],
        }
    )

    out = predict_member3(test_intake, m1_preds, bundle, engine)
    assert list(out.columns) == REQUIRED_OUTPUT_COLUMNS
    assert len(out) == 3
    assert out["complaint_id"].tolist() == ["T001", "T002", "T003"]
    assert (out["predicted_resolution_hours"] >= 0).all()

    # Matched rows have valid probabilities in [0, 1]
    matched_probs = out.loc[out["sla_rule_match_status"] == "matched", "sla_breach_probability"]
    assert len(matched_probs) == 2
    assert ((matched_probs >= 0.0) & (matched_probs <= 1.0)).all()

    # Missing rule row falls back safely to MANUAL_REVIEW without fabricated SLA
    missing_row = out.loc[out["complaint_id"] == "T003"].iloc[0]
    assert missing_row["sla_rule_match_status"] == "missing"
    assert pd.isna(missing_row["applicable_sla_value"])
    assert pd.isna(missing_row["sla_breach_probability"])
    assert missing_row["risk_level"] == "MANUAL_REVIEW"
    assert missing_row["escalation_recommendation"] == "MANUAL_REVIEW"


def test_pipeline_works_when_member1_predictions_are_absent() -> None:
    bundle, engine = _make_synthetic_bundle_and_rules()
    test_intake = pd.DataFrame(
        {
            "complaint_id": ["T010", "T011"],
            "complaint_date": pd.to_datetime(["2026-02-01", "2026-02-01"]),
            "complaint_time": ["09:00:00", "15:00:00"],
            "source": ["Call Centre", "IVRS"],
            "circle_name": ["Circle1", "Circle1"],
            "division_name": ["Div1", "Div1"],
            "sub_division_name": ["SubDiv1", "SubDiv1"],
            "section_name": ["Sec1", "Sec2"],
            "segment_rural_urban": ["URBAN", "RURAL"],
            "category": ["DOM_OTH", "DOM_OTH"],
        }
    )
    out = predict_member3(test_intake, None, bundle, engine)
    assert len(out) == 2
    assert (out["predicted_resolution_hours"] >= 0).all()
    assert (out["escalation_recommendation"] == "MANUAL_REVIEW").all()


def test_reproducible_training_fixed_seed() -> None:
    b1, _ = _make_synthetic_bundle_and_rules()
    b2, _ = _make_synthetic_bundle_and_rules()
    probe = pd.DataFrame(
        {
            "complaint_id": ["P1"],
            "complaint_date": pd.to_datetime(["2025-05-01"]),
            "complaint_time": ["12:00:00"],
            "source": ["Call Centre"],
            "circle_name": ["Circle1"],
            "division_name": ["Div1"],
            "sub_division_name": ["SubDiv1"],
            "section_name": ["Sec1"],
            "segment_rural_urban": ["URBAN"],
            "category": ["DOM_OTH"],
            "complaint_type": ["No Power Supply-Individual"],
            "complaint_sub_type": ["No Power Supply-Individual"],
            "applicable_sla_hours": [6.0],
        }
    )
    assert np.allclose(b1["regression_model"].predict(probe), b2["regression_model"].predict(probe))
    assert np.allclose(b1["breach_classifier"].predict_proba(probe), b2["breach_classifier"].predict_proba(probe))

