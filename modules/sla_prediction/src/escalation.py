"""Configurable SLA Escalation Recommendation Engine (Member 3).

Outputs technical recommendation labels only:
- NO_ESCALATION
- MONITOR
- ESCALATE_TO_OFFICER
- ESCALATE_TO_SUPERVISOR
- MANUAL_REVIEW (when SLA rule is missing, ambiguous, or requires working calendar)

Safety/urgency priority is strictly separate from SLA breach risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class EscalationPolicy:
    monitor_probability_threshold: float = 0.35
    officer_probability_threshold: float = 0.65
    supervisor_probability_threshold: float = 0.85
    monitor_duration_ratio_threshold: float = 0.75
    officer_duration_ratio_threshold: float = 1.00
    supervisor_duration_ratio_threshold: float = 1.50

    @classmethod
    def from_yaml(cls, path: Path) -> "EscalationPolicy":
        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        ep = cfg.get("escalation_policy", {})
        return cls(
            monitor_probability_threshold=float(ep.get("monitor_probability_threshold", 0.35)),
            officer_probability_threshold=float(ep.get("officer_probability_threshold", 0.65)),
            supervisor_probability_threshold=float(ep.get("supervisor_probability_threshold", 0.85)),
            monitor_duration_ratio_threshold=float(ep.get("monitor_duration_ratio_threshold", 0.75)),
            officer_duration_ratio_threshold=float(ep.get("officer_duration_ratio_threshold", 1.00)),
            supervisor_duration_ratio_threshold=float(ep.get("supervisor_duration_ratio_threshold", 1.50)),
        )


def recommend_escalation_single(
    predicted_resolution_hours: float | None,
    applicable_sla_hours: float | None,
    sla_breach_probability: float | None,
    rule_match_status: str,
    policy: EscalationPolicy,
    elapsed_hours: float = 0.0,
) -> str:
    """Compute escalation recommendation for one complaint."""
    if (
        rule_match_status != "matched"
        or applicable_sla_hours is None
        or applicable_sla_hours <= 0
        or sla_breach_probability is None
    ):
        return "MANUAL_REVIEW"

    prob = float(sla_breach_probability)
    effective_hours = max(float(predicted_resolution_hours or 0.0), float(elapsed_hours))
    ratio = effective_hours / float(applicable_sla_hours)

    if prob >= policy.supervisor_probability_threshold or ratio >= policy.supervisor_duration_ratio_threshold:
        return "ESCALATE_TO_SUPERVISOR"
    if prob >= policy.officer_probability_threshold or ratio >= policy.officer_duration_ratio_threshold:
        return "ESCALATE_TO_OFFICER"
    if prob >= policy.monitor_probability_threshold or ratio >= policy.monitor_duration_ratio_threshold:
        return "MONITOR"
    return "NO_ESCALATION"


def recommend_escalation_series(
    predicted_hours: pd.Series,
    applicable_sla_hours: pd.Series,
    breach_probability: pd.Series,
    match_status: pd.Series,
    policy: EscalationPolicy,
    elapsed_hours: pd.Series | float = 0.0,
) -> pd.Series:
    """Vectorized escalation recommendation for batch predictions."""
    sla_h = pd.to_numeric(applicable_sla_hours, errors="coerce")
    pred_h = pd.to_numeric(predicted_hours, errors="coerce").fillna(0.0)
    prob = pd.to_numeric(breach_probability, errors="coerce")
    elap = (
        pd.to_numeric(elapsed_hours, errors="coerce").fillna(0.0)
        if isinstance(elapsed_hours, pd.Series)
        else pd.Series(float(elapsed_hours), index=pred_h.index)
    )

    valid = (match_status == "matched") & sla_h.notna() & (sla_h > 0) & prob.notna()
    out = pd.Series("MANUAL_REVIEW", index=pred_h.index, dtype="object")
    if not valid.any():
        return out

    effective_h = np.maximum(pred_h.loc[valid], elap.loc[valid])
    ratio = effective_h / sla_h.loc[valid]
    p_v = prob.loc[valid]

    rec = pd.Series("NO_ESCALATION", index=p_v.index, dtype="object")
    mon_mask = (p_v >= policy.monitor_probability_threshold) | (ratio >= policy.monitor_duration_ratio_threshold)
    off_mask = (p_v >= policy.officer_probability_threshold) | (ratio >= policy.officer_duration_ratio_threshold)
    sup_mask = (p_v >= policy.supervisor_probability_threshold) | (ratio >= policy.supervisor_duration_ratio_threshold)

    rec.loc[mon_mask] = "MONITOR"
    rec.loc[off_mask] = "ESCALATE_TO_OFFICER"
    rec.loc[sup_mask] = "ESCALATE_TO_SUPERVISOR"
    out.loc[valid] = rec
    return out

