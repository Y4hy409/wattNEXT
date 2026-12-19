"""Chronological training, model comparison, evaluation report & hidden-test output (Member 3)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from modules.sla_prediction.src.completion_target import summarize_exclusions
from modules.sla_prediction.src.data_preprocessing import (
    load_config,
    load_parquet_df,
    prepare_split,
    validate_chronological_order,
)
from modules.sla_prediction.src.escalation import EscalationPolicy
from modules.sla_prediction.src.evaluation import (
    compute_calibration_bins,
    compute_classification_metrics,
    compute_regression_metrics,
    compute_risk_tier_operational_stats,
    compute_subgroup_regression_metrics,
)
from modules.sla_prediction.src.feature_engineering import (
    CAUSAL_BURST_COLS,
    TabularFeatureTransformer,
    compute_causal_burst_features,
)
from modules.sla_prediction.src.prediction_pipeline import predict_member3
from modules.sla_prediction.src.resolution_model import (
    LinearLogRegressor,
    SegmentedMedianRegressor,
    TreeResolutionRegressor,
)
from modules.sla_prediction.src.risk_scoring import RiskThresholds
from modules.sla_prediction.src.sla_breach_model import (
    DeterministicDurationBreachBaseline,
    LinearBreachClassifier,
    MajorityClassBaseline,
    TreeBreachClassifier,
)
from modules.sla_prediction.src.sla_rules import SLARuleEngine


MODULE_DIR = Path(__file__).resolve().parents[1]


def _train_member1_proxy_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, float]:
    """Train a strictly temporary intake-only baseline proxy for Member 1 on `train_df`
    purely so we can report realistic (non-oracle) downstream validation metrics when
    Member 1's actual module (`modules/classification/`) is not yet implemented.
    """
    tr_pair = (train_df["complaint_type"].astype(str) + "||" + train_df["complaint_sub_type"].astype(str))
    va_pair = (val_df["complaint_type"].astype(str) + "||" + val_df["complaint_sub_type"].astype(str))

    labels = sorted(tr_pair.unique().tolist())
    lbl_to_id = {lbl: i for i, lbl in enumerate(labels)}
    y_tr = tr_pair.map(lbl_to_id).to_numpy(dtype=np.int64)

    tf = TabularFeatureTransformer(include_member1_categories=False, include_sla_hours_feature=False)
    X_tr = tf.fit_transform(train_df)
    X_va = tf.transform(val_df)

    clf = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.08,
        max_leaf_nodes=31,
        categorical_features=tf.categorical_mask_,
        random_state=random_seed,
    )
    clf.fit(X_tr, y_tr)
    pred_ids = clf.predict(X_va)
    pred_pairs = [labels[int(i)] for i in pred_ids]
    acc = float(np.mean(np.array(pred_pairs) == va_pair.to_numpy()))

    split_pairs = [p.split("||", 1) for p in pred_pairs]
    proxy_df = pd.DataFrame(
        {
            "complaint_id": val_df["complaint_id"].values,
            "predicted_complaint_type": [sp[0] for sp in split_pairs],
            "predicted_complaint_subtype": [sp[1] for sp in split_pairs],
        }
    )
    return proxy_df, round(acc, 4)


def run_training_and_evaluation(config_path: Path) -> dict[str, Any]:
    t0 = time.time()
    cfg = load_config(config_path)
    data_dir = Path(cfg["data"]["statement_6_dir"])

    sla_mapping_path = MODULE_DIR / "config" / "sla_mapping.yaml"
    risk_cfg_path = MODULE_DIR / "config" / "risk_thresholds.yaml"
    rules_path = data_dir / cfg["data"]["rules_file"]

    rule_engine = SLARuleEngine.from_files(rules_path, sla_mapping_path)
    thresholds = RiskThresholds.from_yaml(risk_cfg_path)
    policy = EscalationPolicy.from_yaml(risk_cfg_path)
    seed = int(cfg["training"]["random_seed"])

    print("1. Loading chronological datasets...")
    raw_train = load_parquet_df(data_dir / cfg["data"]["train_file"])
    raw_val = load_parquet_df(data_dir / cfg["data"]["val_file"])
    raw_test = load_parquet_df(data_dir / cfg["data"]["test_file"])
    validate_chronological_order(raw_train, raw_val, raw_test)

    prep_train = prepare_split(raw_train, "train", rule_engine=rule_engine)
    prep_val = prepare_split(raw_val, "val", rule_engine=rule_engine)
    prep_test = prepare_split(raw_test, "test", rule_engine=None)

    # Compute strictly causal backward-looking intake burst features across chronological intake stream
    print("   Computing strictly causal intake congestion/burst features...")
    intake_stream = pd.concat(
        [
            prep_train.df[["complaint_id", "registration_ts", "section_name", "sub_division_name", "division_name", "circle_name"]],
            prep_val.df[["complaint_id", "registration_ts", "section_name", "sub_division_name", "division_name", "circle_name"]],
            prep_test.df[["complaint_id", "registration_ts", "section_name", "sub_division_name", "division_name", "circle_name"]],
        ],
        ignore_index=True,
    )
    burst_all = compute_causal_burst_features(intake_stream)
    n_tr, n_va = len(prep_train.df), len(prep_val.df)
    for col in CAUSAL_BURST_COLS:
        prep_train.df[col] = burst_all[col].iloc[:n_tr].values
        prep_val.df[col] = burst_all[col].iloc[n_tr : n_tr + n_va].values
        prep_test.df[col] = burst_all[col].iloc[n_tr + n_va :].values

    train_valid = prep_train.df[prep_train.df["target_eligibility"] == "VALID_RESOLVED"].copy()
    val_valid = prep_val.df[prep_val.df["target_eligibility"] == "VALID_RESOLVED"].copy()

    y_tr_hrs = train_valid["actual_resolution_hours"].to_numpy(dtype=np.float64)
    y_va_hrs = val_valid["actual_resolution_hours"].to_numpy(dtype=np.float64)

    print(f"   Train valid resolved rows: {len(train_valid):,} / {len(prep_train.df):,}")
    print(f"   Val valid resolved rows:   {len(val_valid):,} / {len(prep_val.df):,}")

    # 2. Regression Model Comparison (Chronological Val)
    print("2. Training & evaluating resolution duration regression candidates...")
    reg_results: dict[str, dict[str, Any]] = {}
    reg_models: dict[str, Any] = {}

    global_med = float(np.median(y_tr_hrs))
    reg_results["global_median_baseline"] = compute_regression_metrics(
        y_va_hrs, np.full(len(y_va_hrs), global_med)
    )

    seg_med = SegmentedMedianRegressor().fit(train_valid, y_tr_hrs)
    reg_results["segmented_median_baseline"] = compute_regression_metrics(
        y_va_hrs, seg_med.predict(val_valid)
    )
    reg_models["segmented_median_baseline"] = seg_med

    lin_reg = LinearLogRegressor(include_member1_categories=True).fit(train_valid, y_tr_hrs)
    reg_results["ridge_log1p_baseline"] = compute_regression_metrics(
        y_va_hrs, lin_reg.predict(val_valid)
    )
    reg_models["ridge_log1p_baseline"] = lin_reg

    for name, max_rows in [
        ("hgbr_mae", None),
        ("hgbr_mse", None),
        ("xgboost", None),
        ("random_forest", 60000),
    ]:
        print(f"   Training regressor: {name}...")
        m = TreeResolutionRegressor(
            estimator_name=name,
            include_member1_categories=True,
            random_seed=seed,
            max_train_rows=max_rows,
        ).fit(train_valid, y_tr_hrs)
        preds = m.predict(val_valid)
        reg_results[name] = compute_regression_metrics(y_va_hrs, preds)
        reg_models[name] = m

    # Select best regressor by validation MAE (hours)
    best_reg_name = min(reg_results.keys(), key=lambda k: reg_results[k]["mae_hours"])
    best_reg_model = reg_models[best_reg_name]
    print(f"   Best regression model on val MAE: {best_reg_name} ({reg_results[best_reg_name]['mae_hours']} hrs)")

    # Train intake-only fallback regressor (for live intake without Member 1 category)
    print("   Training intake-only fallback regressor (without Member 1 categories)...")
    intake_only_reg = TreeResolutionRegressor(
        estimator_name="hgbr_mae",
        include_member1_categories=False,
        random_seed=seed,
    ).fit(train_valid, y_tr_hrs)
    reg_results["intake_only_hgbr_mae_no_member1"] = compute_regression_metrics(
        y_va_hrs, intake_only_reg.predict(val_valid)
    )

    # Subgroup analysis on best oracle regressor
    best_val_hrs_pred = best_reg_model.predict(val_valid)
    subgroup_by_type = compute_subgroup_regression_metrics(
        val_valid, y_va_hrs, best_val_hrs_pred, ["complaint_type", "complaint_sub_type"]
    )
    subgroup_by_segment = compute_subgroup_regression_metrics(
        val_valid, y_va_hrs, best_val_hrs_pred, ["segment_rural_urban"]
    )
    subgroup_by_source = compute_subgroup_regression_metrics(
        val_valid, y_va_hrs, best_val_hrs_pred, ["source"]
    )

    # 3. SLA Breach Classification Comparison (strictly matched OERC rules only)
    print("3. Training & evaluating SLA breach classifiers on strictly matched rules...")
    tr_breach_mask = (
        (train_valid["sla_rule_match_status"] == "matched")
        & train_valid["actual_sla_breach"].notna()
    )
    va_breach_mask = (
        (val_valid["sla_rule_match_status"] == "matched")
        & val_valid["actual_sla_breach"].notna()
    )
    tr_clf_df = train_valid.loc[tr_breach_mask].copy()
    va_clf_df = val_valid.loc[va_breach_mask].copy()
    y_tr_cls = tr_clf_df["actual_sla_breach"].to_numpy(dtype=np.int64)
    y_va_cls = va_clf_df["actual_sla_breach"].to_numpy(dtype=np.int64)
    print(
        f"   Matched SLA records — Train: {len(tr_clf_df):,} (breach={y_tr_cls.mean():.3f}), "
        f"Val: {len(va_clf_df):,} (breach={y_va_cls.mean():.3f})"
    )

    clf_results: dict[str, Any] = {}
    clf_models: dict[str, Any] = {}
    clf_val_probs: dict[str, np.ndarray] = {}

    maj = MajorityClassBaseline().fit(y_tr_cls)
    maj_prob = maj.predict_proba(len(y_va_cls))
    clf_results["majority_class_baseline"] = compute_classification_metrics(y_va_cls, maj_prob)
    clf_val_probs["majority_class_baseline"] = maj_prob

    det_base = DeterministicDurationBreachBaseline()
    va_pred_hrs_for_clf = best_reg_model.predict(va_clf_df)
    det_prob = det_base.predict_pseudo_proba(
        va_pred_hrs_for_clf,
        va_clf_df["applicable_sla_hours"].to_numpy(dtype=np.float64),
    )
    clf_results["deterministic_regression_baseline"] = compute_classification_metrics(y_va_cls, det_prob)
    clf_val_probs["deterministic_regression_baseline"] = det_prob

    lin_clf = LinearBreachClassifier(random_seed=seed).fit(tr_clf_df, y_tr_cls)
    lin_prob = lin_clf.predict_proba(va_clf_df)
    clf_results["logistic_regression_baseline"] = compute_classification_metrics(y_va_cls, lin_prob)
    clf_models["logistic_regression_baseline"] = lin_clf
    clf_val_probs["logistic_regression_baseline"] = lin_prob

    for cname, cal, max_rows in [
        ("hgbc_raw", False, None),
        ("hgbc_calibrated", True, None),
        ("xgboost_raw", False, None),
        ("xgboost_calibrated", True, None),
        ("random_forest_calibrated", True, 60000),
    ]:
        base_name = cname.replace("_calibrated", "").replace("_raw", "")
        print(f"   Training classifier: {cname}...")
        cm = TreeBreachClassifier(
            estimator_name=base_name,
            random_seed=seed,
            max_train_rows=max_rows,
            calibrate=cal,
        ).fit(tr_clf_df, y_tr_cls)
        cprob = cm.predict_proba(va_clf_df)
        clf_results[cname] = compute_classification_metrics(y_va_cls, cprob)
        clf_models[cname] = cm
        clf_val_probs[cname] = cprob

    # Select best classifier by validation PR-AUC (and low Brier score)
    best_clf_name = max(
        [k for k in clf_models.keys()],
        key=lambda k: (clf_results[k]["pr_auc"] or 0.0, -(clf_results[k]["brier_score"] or 1.0)),
    )
    best_clf_model = clf_models[best_clf_name]
    best_clf_prob = clf_val_probs[best_clf_name]
    print(
        f"   Best breach classifier: {best_clf_name} "
        f"(PR-AUC={clf_results[best_clf_name]['pr_auc']}, ROC-AUC={clf_results[best_clf_name]['roc_auc']}, "
        f"Brier={clf_results[best_clf_name]['brier_score']})"
    )

    calibration_bins = compute_calibration_bins(y_va_cls, best_clf_prob, n_bins=10)

    # 4. Save model bundle
    models_dir = MODULE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / "member3_bundle.joblib"
    model_bundle = {
        "model_version": cfg.get("model_version", "member3-v1.0.0"),
        "rule_version": rule_engine.rule_version,
        "regression_model_name": best_reg_name,
        "regression_model": best_reg_model,
        "intake_only_regression_model": intake_only_reg,
        "breach_classifier_name": best_clf_name,
        "breach_classifier": best_clf_model,
        "risk_thresholds": thresholds,
        "escalation_policy": policy,
        "training_period": f"{cfg['chronological_split']['train_start']}..{cfg['chronological_split']['train_end']}",
        "validation_period": f"{cfg['chronological_split']['val_start']}..{cfg['chronological_split']['val_end']}",
    }
    joblib.dump(model_bundle, bundle_path)
    print(f"   Saved model bundle to {bundle_path}")

    # 5. End-to-End Pipeline Evaluation: Oracle vs Realistic (Internal Member 1 Proxy)
    print("4. Evaluating end-to-end validation pipeline (Oracle vs Realistic proxy)...")
    oracle_m1 = pd.DataFrame(
        {
            "complaint_id": prep_val.df["complaint_id"].values,
            "predicted_complaint_type": prep_val.df["complaint_type"].values,
            "predicted_complaint_subtype": prep_val.df["complaint_sub_type"].values,
        }
    )
    val_oracle_out = predict_member3(prep_val.df, oracle_m1, model_bundle, rule_engine)
    val_oracle_out["actual_sla_breach"] = prep_val.df["actual_sla_breach"].values
    val_oracle_out["actual_resolution_hours"] = prep_val.df["actual_resolution_hours"].values
    risk_tier_stats_oracle = compute_risk_tier_operational_stats(val_oracle_out)

    # Realistic evaluation using an internal intake-only proxy for Member 1
    proxy_m1_val, proxy_acc = _train_member1_proxy_classifier(train_valid, prep_val.df, random_seed=seed)
    val_realistic_out = predict_member3(prep_val.df, proxy_m1_val, model_bundle, rule_engine)
    val_realistic_out["actual_sla_breach"] = prep_val.df["actual_sla_breach"].values
    val_realistic_out["actual_resolution_hours"] = prep_val.df["actual_resolution_hours"].values

    real_valid_reg = val_realistic_out["actual_resolution_hours"].notna()
    realistic_reg_metrics = compute_regression_metrics(
        val_realistic_out.loc[real_valid_reg, "actual_resolution_hours"].to_numpy(),
        val_realistic_out.loc[real_valid_reg, "predicted_resolution_hours"].to_numpy(),
    )
    real_valid_cls = (
        val_realistic_out["actual_sla_breach"].notna()
        & val_realistic_out["sla_breach_probability"].notna()
    )
    realistic_cls_metrics = compute_classification_metrics(
        val_realistic_out.loc[real_valid_cls, "actual_sla_breach"].to_numpy(dtype=np.int64),
        val_realistic_out.loc[real_valid_cls, "sla_breach_probability"].to_numpy(dtype=np.float64),
    )
    risk_tier_stats_realistic = compute_risk_tier_operational_stats(val_realistic_out)

    # Save validation predictions via DuckDB (no pyarrow required)
    val_out_dir = MODULE_DIR / "outputs" / "validation_predictions"
    val_out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    val_export = val_oracle_out.copy()
    for col in val_export.columns:
        if str(val_export[col].dtype) == "Int64":
            val_export[col] = val_export[col].astype("float64")
    con.register("val_df", val_export)
    con.execute(
        f"COPY val_df TO '{(val_out_dir / 'val_predictions_oracle.parquet').as_posix()}' (FORMAT PARQUET)"
    )

    # 6. Hidden-test pipeline check (without withheld columns!)
    print("5. Running hidden-test pipeline (without withheld columns; Member 1 module missing -> safe intake-only + MANUAL_REVIEW SLA fallback)...")
    test_out_dir = MODULE_DIR / "outputs" / "hidden_test_predictions"
    test_out_dir.mkdir(parents=True, exist_ok=True)
    test_preds = predict_member3(prep_test.df, member1_predictions=None, model_bundle=model_bundle, sla_rules=rule_engine)
    test_export = test_preds.copy()
    for col in test_export.columns:
        if str(test_export[col].dtype) == "Int64":
            test_export[col] = test_export[col].astype("float64")
    con.register("test_df", test_export)
    con.execute(
        f"COPY test_df TO '{(test_out_dir / 'hidden_test_predictions_no_member1.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    test_preds.head(1000).to_csv(test_out_dir / "hidden_test_predictions_sample1000.csv", index=False)

    # Operational rule match counts on val
    val_rule_counts = prep_val.df["sla_rule_match_status"].value_counts().to_dict()

    summary: dict[str, Any] = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "member1_module_status": "MISSING (modules/classification/inference.py not yet implemented by Member 1)",
        "target_audit": {
            "train": summarize_exclusions(prep_train.target_audit),
            "val": summarize_exclusions(prep_val.target_audit),
        },
        "sla_rule_match_counts_val": {str(k): int(v) for k, v in val_rule_counts.items()},
        "regression_validation_oracle": reg_results,
        "selected_regression_model": best_reg_name,
        "subgroup_regression_by_type": subgroup_by_type,
        "subgroup_regression_by_segment": subgroup_by_segment,
        "subgroup_regression_by_source": subgroup_by_source,
        "classification_validation_oracle": clf_results,
        "selected_breach_classifier": best_clf_name,
        "calibration_bins_val": calibration_bins,
        "risk_tier_operational_oracle": risk_tier_stats_oracle,
        "realistic_member1_proxy_eval": {
            "proxy_member1_val_exact_pair_accuracy": proxy_acc,
            "regression_metrics": realistic_reg_metrics,
            "classification_metrics_evaluable_matched": realistic_cls_metrics,
            "risk_tier_operational": risk_tier_stats_realistic,
        },
        "hidden_test_summary": {
            "rows": int(len(test_preds)),
            "predicted_resolution_hours_median": round(float(test_preds["predicted_resolution_hours"].median()), 4),
            "predicted_resolution_hours_mean": round(float(test_preds["predicted_resolution_hours"].mean()), 4),
            "escalation_counts": {str(k): int(v) for k, v in test_preds["escalation_recommendation"].value_counts().to_dict().items()},
        },
    }

    reports_dir = MODULE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (reports_dir / "evaluation_report.md").write_text(_render_eval_markdown(summary), encoding="utf-8")
    print(f"Done in {summary['elapsed_seconds']}s!")
    return summary


def _render_eval_markdown(s: dict[str, Any]) -> str:
    lines = [
        "# Member 3 Chronological Validation & Operational Evaluation Report",
        "",
        f"> **Integration Dependency Note:** `{s['member1_module_status']}`. "
        "Therefore, we report **both** Oracle validation (using true `complaint_type`/`complaint_sub_type`) "
        "and a Realistic validation using an internal intake-only Member 1 proxy classifier. "
        "Oracle metrics must **never** be presented as expected hidden-test performance.",
        "",
        "## 1. Target Eligibility & Exclusions",
        "",
    ]
    for sp in ["train", "val"]:
        a = s["target_audit"][sp]
        lines.append(
            f"- **{sp}**: total={a['total_rows']:,}, valid_resolved={a['valid_resolved_rows']:,} ({a['valid_pct']}%), "
            f"excluded_cancelled={a['excluded_cancelled_rows']:,}, excluded_pending_or_open={a['excluded_pending_or_open_rows']:,}, "
            f"excluded_negative_duration={a['excluded_negative_duration_rows']:,}, excluded_invalid_ts={a['excluded_invalid_timestamp_rows']:,}"
        )

    lines.extend([
        "",
        "## 2. Resolution Duration Regression (Chronological Val: Dec 2025–Jan 2026)",
        "",
        f"Selected regressor: **`{s['selected_regression_model']}`**",
        "",
        "| Model | MAE (hrs) | RMSE (hrs) | Median AE (hrs) | R² |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, m in s["regression_validation_oracle"].items():
        lines.append(f"| `{name}` | {m['mae_hours']} | {m['rmse_hours']} | {m['median_ae_hours']} | {m['r2']} |")

    lines.extend([
        "",
        "### Subgroup Regression Error (Selected Model on Val)",
        "",
        "| Type | SubType | N | MAE (hrs) | Median AE (hrs) | Low Sample? |",
        "|---|---|---:|---:|---:|---|",
    ])
    for r in s["subgroup_regression_by_type"]:
        lines.append(
            f"| `{r['complaint_type']}` | `{r['complaint_sub_type']}` | {r['n']:,} | "
            f"{r['mae_hours']} | {r['median_ae_hours']} | {r['low_sample_warning']} |"
        )

    lines.extend([
        "",
        "| Segment | N | MAE (hrs) | Median AE (hrs) |",
        "|---|---:|---:|---:|",
    ])
    for r in s["subgroup_regression_by_segment"]:
        lines.append(f"| `{r['segment_rural_urban']}` | {r['n']:,} | {r['mae_hours']} | {r['median_ae_hours']} |")

    lines.extend([
        "",
        "## 3. SLA Breach Classification (Matched OERC Rules on Val)",
        "",
        f"Val rule match counts: `{s['sla_rule_match_counts_val']}`",
        f"Selected classifier: **`{s['selected_breach_classifier']}`**",
        "",
        "| Model | Accuracy | Prevalence | Pred Rate | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in s["classification_validation_oracle"].items():
        lines.append(
            f"| `{name}` | {m['accuracy']} | {m['positive_prevalence']} | {m['predicted_positive_rate']} | "
            f"{m['precision']} | {m['recall']} | {m['f1']} | {m['roc_auc']} | {m['pr_auc']} | {m['brier_score']} |"
        )

    lines.extend([
        "",
        "### Calibration Bins (Selected Classifier on Val)",
        "",
        "| Predicted Prob Bin | Count | Mean Pred Prob | Observed Breach Rate |",
        "|---|---:|---:|---:|",
    ])
    for b in s["calibration_bins_val"]:
        lines.append(f"| `{b['bin']}` | {b['count']:,} | {b['mean_pred_prob']} | {b['observed_breach_rate']} |")

    lines.extend([
        "",
        "### Risk Tier Operational Analysis (Val, Oracle Categories)",
        "",
        "| Risk Tier | Total Count | Evaluable Breach Count | Observed Breach Rate |",
        "|---|---:|---:|---:|",
    ])
    for r in s["risk_tier_operational_oracle"]:
        lines.append(
            f"| `{r['risk_level']}` | {r['total_count']:,} | {r['evaluable_breach_count']:,} | {r['observed_breach_rate']} |"
        )

    rp = s["realistic_member1_proxy_eval"]
    lines.extend([
        "",
        "## 4. Realistic End-to-End Evaluation (Internal Intake-Only Proxy for Member 1)",
        "",
        f"- Internal Member 1 proxy `(complaint_type, complaint_sub_type)` exact-pair accuracy on val: **{rp['proxy_member1_val_exact_pair_accuracy']}**",
        f"- Realistic Regression (val): MAE=`{rp['regression_metrics']['mae_hours']}` hrs, MedAE=`{rp['regression_metrics']['median_ae_hours']}` hrs, RMSE=`{rp['regression_metrics']['rmse_hours']}` hrs",
        f"- Realistic Breach Classification (on matched proxy-predicted rows): Accuracy=`{rp['classification_metrics_evaluable_matched']['accuracy']}`, Precision=`{rp['classification_metrics_evaluable_matched']['precision']}`, Recall=`{rp['classification_metrics_evaluable_matched']['recall']}`, F1=`{rp['classification_metrics_evaluable_matched']['f1']}`, PR-AUC=`{rp['classification_metrics_evaluable_matched']['pr_auc']}`, ROC-AUC=`{rp['classification_metrics_evaluable_matched']['roc_auc']}`",
        "",
        "## 5. Hidden-Test Pipeline Output (`test/complaints.parquet`)",
        "",
        f"- Output rows: **{s['hidden_test_summary']['rows']:,}** (1-to-1 with input `complaint_id`, zero withheld fields used)",
        f"- Predicted resolution hours (intake-only mode pending Member 1): median=`{s['hidden_test_summary']['predicted_resolution_hours_median']}` hrs, mean=`{s['hidden_test_summary']['predicted_resolution_hours_mean']}` hrs",
        f"- Escalation counts: `{s['hidden_test_summary']['escalation_counts']}`",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Member 3 models chronologically.")
    parser.add_argument(
        "--config",
        type=Path,
        default=MODULE_DIR / "config" / "config.yaml",
    )
    args = parser.parse_args()
    run_training_and_evaluation(args.config)


if __name__ == "__main__":
    main()

