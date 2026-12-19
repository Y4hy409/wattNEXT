"""Fast standalone verification script: loads saved `member3_bundle.joblib` and
computes all regression, classification, confusion-matrix, and risk-tier metrics on `val`.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from modules.sla_prediction.src.data_preprocessing import (
    load_config,
    load_parquet_df,
    prepare_split,
)
from modules.sla_prediction.src.evaluation import (
    compute_classification_metrics,
    compute_regression_metrics,
    compute_risk_tier_operational_stats,
)
from modules.sla_prediction.src.feature_engineering import (
    CAUSAL_BURST_COLS,
    compute_causal_burst_features,
)
from modules.sla_prediction.src.prediction_pipeline import predict_member3
from modules.sla_prediction.src.sla_rules import SLARuleEngine


MODULE_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = load_config(MODULE_DIR / "config" / "config.yaml")
    data_dir = Path(cfg["data"]["statement_6_dir"])
    bundle_path = MODULE_DIR / "models" / "member3_bundle.joblib"

    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Saved bundle not found at {bundle_path}. Run `python -m modules.sla_prediction.src.train_and_evaluate` first."
        )

    bundle = joblib.load(bundle_path)
    rule_engine = SLARuleEngine.from_files(
        data_dir / cfg["data"]["rules_file"],
        MODULE_DIR / "config" / "sla_mapping.yaml",
    )

    print("Loading validation data and causal intake history...")
    con = duckdb.connect()
    tr_intake = con.execute(
        f"""
        SELECT complaint_id, complaint_date, complaint_time,
               section_name, sub_division_name, division_name, circle_name
        FROM '{(data_dir / cfg["data"]["train_file"]).as_posix()}'
        """
    ).fetchdf()
    raw_val = load_parquet_df(data_dir / cfg["data"]["val_file"])

    prep_tr_min = prepare_split(tr_intake, "train_intake", rule_engine=None)
    prep_val = prepare_split(raw_val, "val", rule_engine=rule_engine)

    intake_stream = pd.concat(
        [
            prep_tr_min.df[["complaint_id", "registration_ts", "section_name", "sub_division_name", "division_name", "circle_name"]],
            prep_val.df[["complaint_id", "registration_ts", "section_name", "sub_division_name", "division_name", "circle_name"]],
        ],
        ignore_index=True,
    )
    burst_all = compute_causal_burst_features(intake_stream)
    n_tr = len(prep_tr_min.df)
    for col in CAUSAL_BURST_COLS:
        prep_val.df[col] = burst_all[col].iloc[n_tr:].values

    oracle_m1 = pd.DataFrame(
        {
            "complaint_id": prep_val.df["complaint_id"].values,
            "predicted_complaint_type": prep_val.df["complaint_type"].values,
            "predicted_complaint_subtype": prep_val.df["complaint_sub_type"].values,
        }
    )

    print(f"Scoring {len(prep_val.df):,} validation rows using saved bundle ({bundle['model_version']})...")
    preds = predict_member3(prep_val.df, oracle_m1, bundle, rule_engine)
    preds["actual_resolution_hours"] = prep_val.df["actual_resolution_hours"].values
    preds["actual_sla_breach"] = prep_val.df["actual_sla_breach"].values
    preds["target_eligibility"] = prep_val.df["target_eligibility"].values

    # 1. Regression metrics on valid resolved rows
    valid_reg = preds["target_eligibility"] == "VALID_RESOLVED"
    reg_m = compute_regression_metrics(
        preds.loc[valid_reg, "actual_resolution_hours"].to_numpy(dtype=np.float64),
        preds.loc[valid_reg, "predicted_resolution_hours"].to_numpy(dtype=np.float64),
    )

    # 2. Classification metrics on matched OERC rules
    valid_cls = valid_reg & preds["actual_sla_breach"].notna() & preds["sla_breach_probability"].notna()
    cls_m = compute_classification_metrics(
        preds.loc[valid_cls, "actual_sla_breach"].to_numpy(dtype=np.int64),
        preds.loc[valid_cls, "sla_breach_probability"].to_numpy(dtype=np.float64),
    )

    # 3. Risk tier stats
    tiers = compute_risk_tier_operational_stats(preds)

    print("\n=== Member 3 Saved Model Evaluation on Val (Dec 2025 - Jan 2026) ===")
    print(f"Regression model: {bundle.get('regression_model_name')}")
    print(
        f"  MAE = {reg_m['mae_hours']} hrs | Median AE = {reg_m['median_ae_hours']} hrs | "
        f"RMSE = {reg_m['rmse_hours']} hrs | R2 = {reg_m['r2']} (n={reg_m['n']:,})"
    )
    print(f"\nSLA Breach Classifier: {bundle.get('breach_classifier_name')}")
    print(
        f"  Accuracy  = {cls_m['accuracy']:.4f} ({cls_m['accuracy']*100:.2f}%)"
        f" | Baseline prevalence = {cls_m['positive_prevalence']:.4f}"
    )
    print(
        f"  Precision = {cls_m['precision']:.4f} | Recall = {cls_m['recall']:.4f} | "
        f"F1 = {cls_m['f1']:.4f}"
    )
    print(
        f"  ROC-AUC   = {cls_m['roc_auc']:.4f} | PR-AUC = {cls_m['pr_auc']:.4f} | "
        f"Brier = {cls_m['brier_score']:.4f} (n={cls_m['n']:,})"
    )
    print(f"  Confusion Matrix: {cls_m['confusion_matrix']}")
    print("\nRisk Tier Breakdown:")
    for t in tiers:
        print(
            f"  {t['risk_level']:<14} total={t['total_count']:>6,} | "
            f"evaluable={t['evaluable_breach_count']:>6,} | observed_breach_rate={t['observed_breach_rate']}"
        )


if __name__ == "__main__":
    main()

