"""Resolution duration regression baselines and gradient-boosted models (Member 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from modules.sla_prediction.src.feature_engineering import (
    INTAKE_CATEGORICAL_COLS,
    NUMERIC_TIME_COLS,
    OOFTargetEncoder,
    TabularFeatureTransformer,
    extract_time_features,
)


@dataclass
class SegmentedMedianRegressor:
    """Segmented median duration baseline by (complaint_type, complaint_sub_type, segment)."""

    group_cols: tuple[str, ...] = ("complaint_type", "complaint_sub_type", "segment_rural_urban")
    group_medians_: dict[tuple[str, ...], float] | None = None
    type_medians_: dict[str, float] | None = None
    global_median_: float = 24.0

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "SegmentedMedianRegressor":
        tmp = df.loc[:, [c for c in self.group_cols if c in df.columns]].copy()
        tmp["_y"] = y
        self.global_median_ = float(np.median(y))
        if "complaint_type" in tmp.columns:
            self.type_medians_ = tmp.groupby("complaint_type")["_y"].median().to_dict()
        else:
            self.type_medians_ = {}
        avail_cols = [c for c in self.group_cols if c in tmp.columns]
        if avail_cols:
            grp = tmp.groupby(avail_cols)["_y"].median()
            self.group_medians_ = {
                (k if isinstance(k, tuple) else (k,)): float(v) for k, v in grp.items()
            }
        else:
            self.group_medians_ = {}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        avail_cols = [c for c in self.group_cols if c in df.columns]
        if not avail_cols or not self.group_medians_:
            return np.full(len(df), self.global_median_, dtype=np.float64)

        keys = df[avail_cols].astype(str).itertuples(index=False, name=None)
        types = (
            df["complaint_type"].astype(str).tolist()
            if "complaint_type" in df.columns
            else [""] * len(df)
        )
        preds = np.empty(len(df), dtype=np.float64)
        for i, (k, t) in enumerate(zip(keys, types)):
            if k in self.group_medians_:
                preds[i] = self.group_medians_[k]
            elif self.type_medians_ and t in self.type_medians_:
                preds[i] = self.type_medians_[t]
            else:
                preds[i] = self.global_median_
        return preds


class LinearLogRegressor:
    """Regularized Ridge baseline trained on log1p(actual_resolution_hours)."""

    def __init__(self, include_member1_categories: bool = True, alpha: float = 10.0) -> None:
        self.include_member1_categories = include_member1_categories
        self.alpha = alpha
        self.pipeline_: Pipeline | None = None

    def _make_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        tdf = extract_time_features(df)
        cats = list(INTAKE_CATEGORICAL_COLS)
        if self.include_member1_categories:
            cats += ["complaint_type", "complaint_sub_type"]
        cdf = pd.DataFrame(index=df.index)
        for c in cats:
            cdf[c] = (
                df[c].astype(str) if c in df.columns else pd.Series("UNKNOWN", index=df.index)
            )
        return pd.concat([tdf, cdf], axis=1)

    def fit(self, df: pd.DataFrame, y_hours: np.ndarray) -> "LinearLogRegressor":
        X = self._make_frame(df)
        cat_cols = [c for c in X.columns if c not in NUMERIC_TIME_COLS]
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_TIME_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )
        self.pipeline_ = Pipeline([("pre", pre), ("ridge", Ridge(alpha=self.alpha))])
        self.pipeline_.fit(X, np.log1p(np.clip(y_hours, 0.0, None)))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("LinearLogRegressor must be fitted before predict().")
        X = self._make_frame(df)
        log_pred = self.pipeline_.predict(X)
        return np.clip(np.expm1(log_pred), 0.0, None)


class TreeResolutionRegressor:
    """Wrapper for HGBR / RandomForest / XGBRegressor trained on log1p(hours) with causal + OOF features."""

    def __init__(
        self,
        estimator_name: str,
        include_member1_categories: bool = True,
        random_seed: int = 42,
        max_train_rows: int | None = None,
        use_oof_encodings: bool = True,
        recency_decay_per_day: float = 0.006,
    ) -> None:
        self.estimator_name = estimator_name
        self.include_member1_categories = include_member1_categories
        self.random_seed = random_seed
        self.max_train_rows = max_train_rows
        self.use_oof_encodings = use_oof_encodings
        self.recency_decay_per_day = recency_decay_per_day
        self.transformer = TabularFeatureTransformer(
            include_member1_categories=include_member1_categories,
            include_sla_hours_feature=False,
            include_burst_features=True,
        )
        self.oof_encoder_: OOFTargetEncoder | None = None
        self.model_: Any = None

    def _prepare_oof_source(self, df: pd.DataFrame) -> pd.DataFrame:
        tdf = extract_time_features(df)
        work = df.copy()
        work["reg_hour"] = tdf["reg_hour"]
        work["reg_dayofweek"] = tdf["reg_dayofweek"]
        return work

    def fit(
        self,
        df: pd.DataFrame,
        y_hours: np.ndarray,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
    ) -> "TreeResolutionRegressor":
        fit_df = df
        fit_y = y_hours
        if self.max_train_rows and len(df) > self.max_train_rows:
            rng = np.random.default_rng(self.random_seed)
            idx = np.sort(rng.choice(len(df), size=self.max_train_rows, replace=False))
            fit_df = df.iloc[idx]
            fit_y = y_hours[idx]

        y_log = np.log1p(np.clip(fit_y, 0.0, None))

        extra_num_df: pd.DataFrame | None = None
        if self.use_oof_encodings:
            if self.include_member1_categories:
                specs = [
                    ("enc_log_sec_type_seg", ["section_name", type_col, "segment_rural_urban"], 10.0),
                    ("enc_log_sec_sub", ["section_name", subtype_col], 10.0),
                    ("enc_log_div_type_seg", ["division_name", type_col, "segment_rural_urban"], 10.0),
                    ("enc_log_cat_type", ["category", type_col], 10.0),
                ]
            else:
                specs = [
                    ("enc_log_sec_seg", ["section_name", "segment_rural_urban"], 10.0),
                    ("enc_log_div_seg", ["division_name", "segment_rural_urban"], 10.0),
                    ("enc_log_cat_seg", ["category", "segment_rural_urban"], 10.0),
                ]
            self.oof_encoder_ = OOFTargetEncoder(group_specs=specs, n_splits=5)
            extra_num_df = self.oof_encoder_.fit_transform(
                self._prepare_oof_source(fit_df), y_log
            )

        X = self.transformer.fit_transform(
            fit_df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_num_df
        )

        sample_weight: np.ndarray | None = None
        if self.recency_decay_per_day > 0 and "complaint_date" in fit_df.columns and len(fit_df) > 10:
            dates = pd.to_datetime(fit_df["complaint_date"], errors="coerce")
            if dates.notna().all():
                days = (dates - dates.min()).dt.days.to_numpy(dtype=np.float32)
                sample_weight = np.exp(self.recency_decay_per_day * (days - days.max()))

        if self.estimator_name == "hgbr_mae":
            self.model_ = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=50,
                l2_regularization=1.0,
                categorical_features=self.transformer.categorical_mask_,
                random_state=self.random_seed,
            )
            self.model_.fit(X, y_log, sample_weight=sample_weight)
        elif self.estimator_name == "hgbr_mse":
            self.model_ = HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=50,
                l2_regularization=1.0,
                categorical_features=self.transformer.categorical_mask_,
                random_state=self.random_seed,
            )
            self.model_.fit(X, y_log, sample_weight=sample_weight)
        elif self.estimator_name == "xgboost":
            X_cat = self.transformer.transform_dataframe_categorical(
                fit_df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_num_df
            )
            self.model_ = XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=20,
                objective="reg:absoluteerror",
                tree_method="hist",
                enable_categorical=True,
                random_state=self.random_seed,
                n_jobs=4,
            )
            self.model_.fit(X_cat, y_log, sample_weight=sample_weight)
        elif self.estimator_name == "random_forest":
            self.model_ = RandomForestRegressor(
                n_estimators=40,
                max_depth=12,
                min_samples_leaf=25,
                random_state=self.random_seed,
                n_jobs=1,
            )
            self.model_.fit(X, y_log, sample_weight=sample_weight)
        else:
            raise ValueError(f"Unsupported estimator_name: {self.estimator_name}")

        return self

    def predict(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before predict().")
        extra_num_df = (
            self.oof_encoder_.transform(self._prepare_oof_source(df))
            if self.oof_encoder_ is not None
            else None
        )
        if self.estimator_name == "xgboost":
            X_in: Any = self.transformer.transform_dataframe_categorical(
                df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_num_df
            )
        else:
            X_in = self.transformer.transform(
                df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_num_df
            )
        log_pred = self.model_.predict(X_in)
        return np.clip(np.expm1(log_pred), 0.0, None)


FAST_OUTAGE_TYPES = frozenset(
    {
        "No Power Supply-Individual",
        "No Power Supply-Area",
        "Emergency",
    }
)


class DualRegimeResolutionRegressor:
    """Two specialized regressors separating fast outages from long-cycle complaints.

    - Fast regime: `No Power Supply-Individual`, `No Power Supply-Area`, `Emergency`.
    - Long regime: `Meter Management`, `Billing Matters`, `Supply Issues`, `Meter Reading`, etc.
    """

    def __init__(
        self,
        fast_estimator_name: str = "hgbr_mse",
        long_estimator_name: str = "hgbr_mse",
        random_seed: int = 42,
        use_oof_encodings: bool = True,
        recency_decay_per_day: float = 0.006,
    ) -> None:
        self.fast_estimator_name = fast_estimator_name
        self.long_estimator_name = long_estimator_name
        self.random_seed = random_seed
        self.use_oof_encodings = use_oof_encodings
        self.recency_decay_per_day = recency_decay_per_day
        self.fast_model_: TreeResolutionRegressor | None = None
        self.long_model_: TreeResolutionRegressor | None = None
        self.fallback_median_: float = 24.0

    @staticmethod
    def _is_fast_mask(df: pd.DataFrame, type_col: str) -> np.ndarray:
        if type_col not in df.columns:
            return np.ones(len(df), dtype=bool)
        vals = df[type_col].astype("string").str.strip().fillna("")
        return vals.isin(FAST_OUTAGE_TYPES).to_numpy(dtype=bool)

    def fit(
        self,
        df: pd.DataFrame,
        y_hours: np.ndarray,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
    ) -> "DualRegimeResolutionRegressor":
        y_arr = np.asarray(y_hours, dtype=np.float64)
        self.fallback_median_ = float(np.median(y_arr)) if len(y_arr) else 24.0
        fast_mask = self._is_fast_mask(df, type_col)
        long_mask = ~fast_mask

        if fast_mask.any():
            self.fast_model_ = TreeResolutionRegressor(
                estimator_name=self.fast_estimator_name,
                include_member1_categories=True,
                random_seed=self.random_seed,
                use_oof_encodings=self.use_oof_encodings,
                recency_decay_per_day=self.recency_decay_per_day,
            ).fit(
                df.loc[fast_mask].reset_index(drop=True),
                y_arr[fast_mask],
                type_col=type_col,
                subtype_col=subtype_col,
            )

        if long_mask.any():
            self.long_model_ = TreeResolutionRegressor(
                estimator_name=self.long_estimator_name,
                include_member1_categories=True,
                random_seed=self.random_seed,
                use_oof_encodings=self.use_oof_encodings,
                recency_decay_per_day=self.recency_decay_per_day,
            ).fit(
                df.loc[long_mask].reset_index(drop=True),
                y_arr[long_mask],
                type_col=type_col,
                subtype_col=subtype_col,
            )

        return self

    def predict(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
    ) -> np.ndarray:
        preds = np.full(len(df), self.fallback_median_, dtype=np.float64)
        if len(df) == 0:
            return preds

        fast_mask = self._is_fast_mask(df, type_col)
        long_mask = ~fast_mask

        if fast_mask.any():
            model = self.fast_model_ or self.long_model_
            if model is not None:
                preds[fast_mask] = model.predict(
                    df.loc[fast_mask], type_col=type_col, subtype_col=subtype_col
                )

        if long_mask.any():
            model = self.long_model_ or self.fast_model_
            if model is not None:
                preds[long_mask] = model.predict(
                    df.loc[long_mask], type_col=type_col, subtype_col=subtype_col
                )

        return np.clip(preds, 0.0, None)
