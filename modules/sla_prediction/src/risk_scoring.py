"""Configurable SLA Risk Scoring (Member 3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class RiskThresholds:
    low_max_probability: float = 0.35
    medium_max_probability: float = 0.65
    score_scale: float = 100.0

    @classmethod
    def from_yaml(cls, path: Path) -> "RiskThresholds":
        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        rt = cfg.get("risk_tiers", {})
        return cls(
            low_max_probability=float(rt.get("low_max_probability", 0.35)),
            medium_max_probability=float(rt.get("medium_max_probability", 0.65)),
            score_scale=float(rt.get("score_scale", 100.0)),
        )


def score_risk_single(
    sla_breach_probability: float | None,
    rule_match_status: str,
    thresholds: RiskThresholds,
) -> tuple[float | None, str]:
    """Convert calibrated breach probability into `(risk_score, risk_level)`.

    Returns `(None, 'MANUAL_REVIEW')` if rule is missing/ambiguous or probability is unavailable.
    """
    if rule_match_status != "matched" or sla_breach_probability is None or np.isnan(sla_breach_probability):
        return None, "MANUAL_REVIEW"

    prob = float(np.clip(sla_breach_probability, 0.0, 1.0))
    risk_score = round(prob * thresholds.score_scale, 2)
    if prob < thresholds.low_max_probability:
        return risk_score, "Low"
    if prob < thresholds.medium_max_probability:
        return risk_score, "Medium"
    return risk_score, "High"


def score_risk_series(
    probabilities: pd.Series,
    match_status: pd.Series,
    thresholds: RiskThresholds,
) -> pd.DataFrame:
    """Vectorized risk scoring for batch predictions."""
    matched = (match_status == "matched") & probabilities.notna()
    probs = pd.to_numeric(probabilities, errors="coerce").clip(0.0, 1.0)

    risk_score = pd.Series(np.nan, index=probabilities.index, dtype="float64")
    risk_level = pd.Series("MANUAL_REVIEW", index=probabilities.index, dtype="object")

    risk_score.loc[matched] = np.round(probs.loc[matched] * thresholds.score_scale, 2)
    low_mask = matched & (probs < thresholds.low_max_probability)
    med_mask = matched & (probs >= thresholds.low_max_probability) & (probs < thresholds.medium_max_probability)
    high_mask = matched & (probs >= thresholds.medium_max_probability)

    risk_level.loc[low_mask] = "Low"
    risk_level.loc[med_mask] = "Medium"
    risk_level.loc[high_mask] = "High"

    return pd.DataFrame(
        {"risk_score": risk_score, "risk_level": risk_level},
        index=probabilities.index,
    )

