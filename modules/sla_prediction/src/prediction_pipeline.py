"""Batch & hidden-test prediction pipeline for Member 3."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from modules.sla_prediction.src.data_preprocessing import (
    FORBIDDEN_OUTCOME_COLUMNS,
    clean_categorical_columns,
)
from modules.sla_prediction.src.escalation import (
    EscalationPolicy,
    recommend_escalation_series,
)
from modules.sla_prediction.src.feature_engineering import (
    CAUSAL_BURST_COLS,
    compute_causal_burst_features,
)
from modules.sla_prediction.src.risk_scoring import RiskThresholds, score_risk_series
from modules.sla_prediction.src.sla_rules import SLARuleEngine


REQUIRED_OUTPUT_COLUMNS = [
    "complaint_id",
    "predicted_complaint_type",
    "predicted_complaint_subtype",
    "predicted_resolution_hours",
    "applicable_sla_value",
    "applicable_sla_unit",
    "sla_rule_match_status",
    "sla_breach_probability",
    "predicted_sla_breach",
    "risk_score",
    "risk_level",
    "escalation_recommendation",
    "model_version",
    "rule_version",
]


def _strip_withheld_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Drop outcome columns except `complaint_id` so inference cannot read withheld targets."""
    drop_cols = [c for c in df.columns if c in FORBIDDEN_OUTCOME_COLUMNS and c != "complaint_id"]
    if drop_cols:
        return df.drop(columns=drop_cols)
    return df.copy()


def _align_member1_predictions(
    intake_df: pd.DataFrame,
    member1_predictions: pd.DataFrame | None,
) -> tuple[pd.Series, pd.Series]:
    """Validate and align Member 1 predictions 1-to-1 by `complaint_id`."""
    if member1_predictions is None:
        empty = pd.Series([None] * len(intake_df), index=intake_df.index, dtype="object")
        return empty, empty.copy()

    if "complaint_id" not in intake_df.columns or "complaint_id" not in member1_predictions.columns:
        raise ValueError("Both intake_data and member1_predictions must include `complaint_id`.")

    if member1_predictions["complaint_id"].duplicated().any():
        raise ValueError("Duplicate `complaint_id` rows found in member1_predictions.")

    type_col = (
        "predicted_complaint_type"
        if "predicted_complaint_type" in member1_predictions.columns
        else "complaint_type"
    )
    subtype_col = (
        "predicted_complaint_subtype"
        if "predicted_complaint_subtype" in member1_predictions.columns
        else "complaint_sub_type"
    )
    if type_col not in member1_predictions.columns:
        raise ValueError(
            "member1_predictions must contain `predicted_complaint_type` (or `complaint_type`)."
        )

    cols = ["complaint_id", type_col] + ([subtype_col] if subtype_col in member1_predictions.columns else [])
    merged = intake_df[["complaint_id"]].merge(
        member1_predictions[cols],
        on="complaint_id",
        how="left",
        validate="one_to_one",
    )
    merged.index = intake_df.index
    pred_type = merged[type_col].astype("object").where(merged[type_col].notna(), None)
    pred_sub = (
        merged[subtype_col].astype("object").where(merged[subtype_col].notna(), None)
        if subtype_col in merged.columns
        else pd.Series([None] * len(intake_df), index=intake_df.index, dtype="object")
    )
    return pred_type, pred_sub


def predict_member3(
    intake_data: pd.DataFrame,
    member1_predictions: pd.DataFrame | None,
    model_bundle: dict[str, Any],
    sla_rules: SLARuleEngine,
    breach_decision_threshold: float = 0.5,
    elapsed_hours: pd.Series | float = 0.0,
) -> pd.DataFrame:
    """Return one Member 3 prediction row per complaint in `intake_data`.

    Never uses withheld fields (`complaint_status`, `completion_by_date`,
    `completion_time`, `office_that_resolved_it`). Handles missing Member 1
    predictions and missing/ambiguous SLA rules safely with `MANUAL_REVIEW`.
    """
    if "complaint_id" not in intake_data.columns:
        raise ValueError("intake_data must include `complaint_id`.")

    work = _strip_withheld_outcomes(intake_data)
    work = clean_categorical_columns(
        work,
        [
            "source",
            "circle_name",
            "division_name",
            "sub_division_name",
            "section_name",
            "segment_rural_urban",
            "category",
        ],
    )

    pred_type, pred_sub = _align_member1_predictions(work, member1_predictions)
    work["complaint_type"] = pred_type
    work["complaint_sub_type"] = pred_sub

    # 1. Compute causal burst features if not already attached (uses registration_ts & hierarchy only)
    if not all(c in work.columns for c in CAUSAL_BURST_COLS):
        burst_df = compute_causal_burst_features(work)
        for col in burst_df.columns:
            work[col] = burst_df[col]

    # 2. SLA Rule lookup using Member 1 predicted type/subtype + intake segment
    rule_df = sla_rules.lookup_dataframe(
        work,
        type_col="complaint_type",
        subtype_col="complaint_sub_type",
        segment_col="segment_rural_urban",
    )
    for col in rule_df.columns:
        work[col] = rule_df[col]

    # 2. Resolution duration prediction
    reg_model = model_bundle["regression_model"]
    intake_reg_model = model_bundle.get("intake_only_regression_model")

    has_m1 = work["complaint_type"].notna()
    pred_hours = pd.Series(np.nan, index=work.index, dtype="float64")
    if has_m1.any():
        m1_slice = work.loc[has_m1].copy()
        m1_slice["complaint_type"] = m1_slice["complaint_type"].astype(str)
        m1_slice["complaint_sub_type"] = m1_slice["complaint_sub_type"].fillna("UNKNOWN").astype(str)
        pred_hours.loc[has_m1] = reg_model.predict(m1_slice)

    if (~has_m1).any():
        if intake_reg_model is not None:
            pred_hours.loc[~has_m1] = intake_reg_model.predict(work.loc[~has_m1])
        else:
            fallback_slice = work.loc[~has_m1].copy()
            fallback_slice["complaint_type"] = "UNKNOWN"
            fallback_slice["complaint_sub_type"] = "UNKNOWN"
            pred_hours.loc[~has_m1] = reg_model.predict(fallback_slice)

    # 3. SLA Breach probability ONLY for matched rules with valid calendar hours
    clf = model_bundle["breach_classifier"]
    matched_mask = (
        (work["sla_rule_match_status"] == "matched")
        & work["applicable_sla_hours"].notna()
        & has_m1
    )
    breach_prob = pd.Series(np.nan, index=work.index, dtype="float64")
    pred_breach = pd.Series(pd.NA, index=work.index, dtype="Int64")

    if matched_mask.any():
        clf_slice = work.loc[matched_mask].copy()
        clf_slice["complaint_type"] = clf_slice["complaint_type"].astype(str)
        clf_slice["complaint_sub_type"] = clf_slice["complaint_sub_type"].fillna("UNKNOWN").astype(str)
        probs = clf.predict_proba(clf_slice)
        breach_prob.loc[matched_mask] = np.round(probs, 6)
        pred_breach.loc[matched_mask] = (probs >= breach_decision_threshold).astype("int64")

    # 4. Risk scoring & escalation recommendation
    rt_cfg = model_bundle.get("risk_thresholds")
    thresholds = (
        rt_cfg if isinstance(rt_cfg, RiskThresholds) else RiskThresholds(**(rt_cfg or {}))
    )
    ep_cfg = model_bundle.get("escalation_policy")
    policy = (
        ep_cfg if isinstance(ep_cfg, EscalationPolicy) else EscalationPolicy(**(ep_cfg or {}))
    )

    risk_df = score_risk_series(breach_prob, work["sla_rule_match_status"], thresholds)
    esc_series = recommend_escalation_series(
        predicted_hours=pred_hours,
        applicable_sla_hours=work["applicable_sla_hours"],
        breach_probability=breach_prob,
        match_status=work["sla_rule_match_status"],
        policy=policy,
        elapsed_hours=elapsed_hours,
    )

    out = pd.DataFrame(
        {
            "complaint_id": work["complaint_id"].values,
            "predicted_complaint_type": pred_type.values,
            "predicted_complaint_subtype": pred_sub.values,
            "predicted_resolution_hours": np.round(pred_hours.values, 4),
            "applicable_sla_value": work["applicable_sla_value"].values,
            "applicable_sla_unit": work["applicable_sla_unit"].values,
            "sla_rule_match_status": work["sla_rule_match_status"].values,
            "sla_breach_probability": breach_prob.values,
            "predicted_sla_breach": pred_breach.values,
            "risk_score": risk_df["risk_score"].values,
            "risk_level": risk_df["risk_level"].values,
            "escalation_recommendation": esc_series.values,
            "model_version": model_bundle.get("model_version", "member3-v1.0.0"),
            "rule_version": work["rule_version"].values,
        }
    )
    return out[REQUIRED_OUTPUT_COLUMNS]

