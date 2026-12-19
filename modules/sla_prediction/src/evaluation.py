"""Comprehensive evaluation metrics, subgroup checks & calibration (Member 3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return {
        "n": int(len(y_t)),
        "mae_hours": round(float(mean_absolute_error(y_t, y_p)), 4),
        "rmse_hours": round(float(root_mean_squared_error(y_t, y_p)), 4),
        "median_ae_hours": round(float(median_absolute_error(y_t, y_p)), 4),
        "r2": round(float(r2_score(y_t, y_p)), 4),
    }


def compute_subgroup_regression_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_cols: list[str],
    min_samples: int = 20,
) -> list[dict[str, Any]]:
    tmp = df[group_cols].copy()
    tmp["_y_true"] = y_true
    tmp["_y_pred"] = y_pred
    tmp["_abs_err"] = np.abs(tmp["_y_true"] - tmp["_y_pred"])
    rows: list[dict[str, Any]] = []
    for keys, grp in tmp.groupby(group_cols, dropna=False):
        n = len(grp)
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row: dict[str, Any] = {col: str(val) for col, val in zip(group_cols, key_tuple)}
        row["n"] = int(n)
        row["low_sample_warning"] = n < min_samples
        row["mae_hours"] = round(float(grp["_abs_err"].mean()), 4)
        row["median_ae_hours"] = round(float(grp["_abs_err"].median()), 4)
        row["mean_actual_hours"] = round(float(grp["_y_true"].mean()), 4)
        row["mean_pred_hours"] = round(float(grp["_y_pred"].mean()), 4)
        rows.append(row)
    rows.sort(key=lambda r: r["n"], reverse=True)
    return rows


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_hat = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_t, y_hat, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_t) if len(y_t) > 0 else 0.0
    return {
        "n": int(len(y_t)),
        "accuracy": round(float(acc), 4),
        "positive_prevalence": round(float(np.mean(y_t)), 4),
        "predicted_positive_rate": round(float(np.mean(y_hat)), 4),
        "threshold": float(threshold),
        "precision": round(float(precision_score(y_t, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score_safe(y_t, y_hat)), 4),
        "f1": round(float(f1_score(y_t, y_hat, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_t, p)), 4) if len(np.unique(y_t)) > 1 else None,
        "pr_auc": round(float(average_precision_score(y_t, p)), 4) if len(np.unique(y_t)) > 1 else None,
        "brier_score": round(float(brier_score_loss(y_t, p)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def recall_score_safe(y_true: np.ndarray, y_hat: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_hat == 1)))
    fn = int(np.sum((y_true == 1) & (y_hat == 0)))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    y_t = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        bins.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                "count": cnt,
                "mean_pred_prob": round(float(np.mean(p[mask])), 4) if cnt > 0 else None,
                "observed_breach_rate": round(float(np.mean(y_t[mask])), 4) if cnt > 0 else None,
            }
        )
    return bins


def compute_risk_tier_operational_stats(
    df: pd.DataFrame,
    risk_level_col: str = "risk_level",
    actual_breach_col: str = "actual_sla_breach",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tier, grp in df.groupby(risk_level_col, dropna=False):
        valid = grp[actual_breach_col].dropna()
        rows.append(
            {
                "risk_level": str(tier),
                "total_count": int(len(grp)),
                "evaluable_breach_count": int(len(valid)),
                "observed_breach_rate": round(float(valid.astype(float).mean()), 4) if len(valid) > 0 else None,
            }
        )
    order = {"Low": 0, "Medium": 1, "High": 2, "MANUAL_REVIEW": 3}
    rows.sort(key=lambda r: order.get(r["risk_level"], 99))
    return rows

