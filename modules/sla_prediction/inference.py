"""FastAPI Integration Entry Point for Member 3 (Kameshwar S).

Exposes `predict_sla(payload: dict) -> dict` matching `shared/contracts.py`
(`SlaPredictionInput` -> `SlaPredictionOutput`).
"""

from __future__ import annotations

import functools
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from modules.sla_prediction.src.data_preprocessing import load_config
from modules.sla_prediction.src.risk_scoring import RiskThresholds, score_risk_single
from modules.sla_prediction.src.sla_rules import SLARuleEngine


MODULE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = MODULE_DIR / "config" / "config.yaml"
MAPPING_PATH = MODULE_DIR / "config" / "sla_mapping.yaml"
RISK_PATH = MODULE_DIR / "config" / "risk_thresholds.yaml"
BUNDLE_PATH = MODULE_DIR / "models" / "member3_bundle.joblib"


@functools.lru_cache(maxsize=1)
def _load_runtime_assets() -> tuple[dict[str, Any] | None, SLARuleEngine | None]:
    bundle = joblib.load(BUNDLE_PATH) if BUNDLE_PATH.exists() else None
    cfg = load_config(CONFIG_PATH) if CONFIG_PATH.exists() else {}
    s6_dir = Path(os.getenv("STATEMENT_6_DIR") or cfg.get("data", {}).get("statement_6_dir", ""))

    rules_file = cfg.get("data", {}).get("rules_file", "reference/response_time_rules.parquet")
    rules_path = s6_dir / rules_file if str(s6_dir) else None
    if rules_path and not rules_path.exists():
        csv_alt = s6_dir / "reference" / "response_time_rules.csv"
        rules_path = csv_alt if csv_alt.exists() else None

    engine = (
        SLARuleEngine.from_files(rules_path, MAPPING_PATH)
        if rules_path and rules_path.exists() and MAPPING_PATH.exists()
        else None
    )
    return bundle, engine


def _parse_received_at(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val
    if isinstance(val, str):
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    return datetime.now(timezone.utc)


def predict_sla(payload: dict[str, Any]) -> dict[str, Any]:
    """Contract-compliant SLA & resolution-time predictor for `backend/app/adapters/module_adapters.py`."""
    bundle, engine = _load_runtime_assets()

    category = payload.get("category")
    sub_category = payload.get("sub_category")
    segment = (payload.get("segment_rural_urban") or "URBAN").upper()
    jur = payload.get("jurisdiction") or {}
    received_at = _parse_received_at(payload.get("received_at"))
    avail = payload.get("available_features") or {}

    if bundle is None or engine is None:
        return {
            "estimated_resolution_hours": None,
            "sla_deadline": None,
            "sla_breach_risk": "unknown",
            "risk_probability": None,
            "confidence": "low",
            "rule_reference": "Member 3 artifacts or official rules file unavailable locally",
            "needs_human_review": True,
            "model_version": "member3-artifact-missing-fallback",
            "is_stub": True,
        }

    # Build a 1-row intake DataFrame strictly without outcome columns
    row = pd.DataFrame(
        [
            {
                "complaint_id": "LIVE-INTAKE",
                "complaint_date": received_at.strftime("%Y-%m-%d"),
                "complaint_time": received_at.strftime("%H:%M:%S"),
                "registration_ts": received_at,
                "source": avail.get("source_channel") or "Web Portal",
                "circle_name": jur.get("circle") or "UNKNOWN",
                "division_name": jur.get("division") or "UNKNOWN",
                "sub_division_name": jur.get("subdivision") or "UNKNOWN",
                "section_name": jur.get("section") or "UNKNOWN",
                "segment_rural_urban": segment,
                "category": avail.get("consumer_category") or "DOM_OTH",
                "complaint_type": category or "UNKNOWN",
                "complaint_sub_type": sub_category or (category or "UNKNOWN"),
            }
        ]
    )

    if category:
        est_hours = float(bundle["regression_model"].predict(row)[0])
    elif bundle.get("intake_only_regression_model") is not None:
        est_hours = float(bundle["intake_only_regression_model"].predict(row)[0])
    else:
        est_hours = float(bundle["regression_model"].predict(row)[0])

    est_hours = round(max(est_hours, 0.0), 4)
    rule = engine.lookup(category, sub_category, segment)

    if (
        rule.sla_rule_match_status == "matched"
        and rule.applicable_sla_hours is not None
        and not rule.requires_working_calendar
        and category is not None
    ):
        row["applicable_sla_hours"] = rule.applicable_sla_hours
        prob = float(bundle["breach_classifier"].predict_proba(row)[0])
        prob = round(min(max(prob, 0.0), 1.0), 6)

        thresholds = bundle.get("risk_thresholds") or RiskThresholds.from_yaml(RISK_PATH)
        _, risk_level = score_risk_single(prob, rule.sla_rule_match_status, thresholds)

        risk_contract = risk_level.lower() if risk_level in {"Low", "Medium", "High"} else "unknown"
        confidence = "high" if (prob <= 0.2 or prob >= 0.8) else "medium"
        deadline = received_at + timedelta(hours=float(rule.applicable_sla_hours))

        return {
            "estimated_resolution_hours": est_hours,
            "sla_deadline": deadline,
            "sla_breach_risk": risk_contract,
            "risk_probability": prob,
            "confidence": confidence,
            "rule_reference": rule.rule_reference,
            "needs_human_review": risk_contract == "high",
            "model_version": str(bundle.get("model_version", "member3-v1.0.0")),
            "is_stub": False,
        }

    return {
        "estimated_resolution_hours": est_hours,
        "sla_deadline": None,
        "sla_breach_risk": "unknown",
        "risk_probability": None,
        "confidence": "low",
        "rule_reference": rule.rule_reference or rule.notes,
        "needs_human_review": True,
        "model_version": str(bundle.get("model_version", "member3-v1.0.0")),
        "is_stub": False,
    }

