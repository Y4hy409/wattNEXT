"""SLA breach classification baselines, learned classifiers, and calibration (Member 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from modules.sla_prediction.src.feature_engineering import (
    INTAKE_CATEGORICAL_COLS,
    NUMERIC_TIME_COLS,
    OOFTargetEncoder,
    TabularFeatureTransformer,
    extract_time_features,
)


@dataclass
class MajorityClassBaseline:
    """Predicts constant positive prevalence learned from training data."""

    positive_rate_: float = 0.5
    majority_class_: int = 0

    def fit(self, y: np.ndarray) -> "MajorityClassBaseline":
        self.positive_rate_ = float(np.mean(y))
        self.majority_class_ = int(self.positive_rate_ >= 0.5)
        return self

    def predict_proba(self, n_rows: int) -> np.ndarray:
        return np.full(n_rows, self.positive_rate_, dtype=np.float64)


class DeterministicDurationBreachBaseline:
    """Compares predicted resolution hours against applicable official SLA hours."""

    def __init__(self, steepness: float = 2.0) -> None:
        self.steepness = steepness

    def predict_breach_flag(
        self,
        predicted_hours: np.ndarray,
        applicable_sla_hours: np.ndarray,
    ) -> np.ndarray:
        return (predicted_hours > applicable_sla_hours).astype(np.int64)

    def predict_pseudo_proba(
        self,
        predicted_hours: np.ndarray,
        applicable_sla_hours: np.ndarray,
    ) -> np.ndarray:
        safe_pred = np.clip(predicted_hours, 1e-4, None)
        safe_sla = np.clip(applicable_sla_hours, 1e-4, None)
        z = self.steepness * np.log(safe_pred / safe_sla)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


class LinearBreachClassifier:
    """Logistic Regression baseline with one-hot intake + category + SLA-hours features."""

    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = random_seed
        self.pipeline_: Pipeline | None = None

    def _make_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        tdf = extract_time_features(df)
        sla_h = pd.to_numeric(df["applicable_sla_hours"], errors="coerce").fillna(-1.0)
        tdf["applicable_sla_hours"] = sla_h.astype(np.float32)
        cat_cols = list(INTAKE_CATEGORICAL_COLS) + ["complaint_type", "complaint_sub_type"]
        cdf = pd.DataFrame(index=df.index)
        for c in cat_cols:
            cdf[c] = (
                df[c].astype(str) if c in df.columns else pd.Series("UNKNOWN", index=df.index)
            )
        return pd.concat([tdf, cdf], axis=1)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "LinearBreachClassifier":
        X = self._make_frame(df)
        num_cols = list(NUMERIC_TIME_COLS) + ["applicable_sla_hours"]
        cat_cols = [c for c in X.columns if c not in num_cols]
        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )
        self.pipeline_ = Pipeline(
            [
                ("pre", pre),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        random_state=self.random_seed,
                    ),
                ),
            ]
        )
        self.pipeline_.fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("LinearBreachClassifier must be fitted before predict_proba().")
        X = self._make_frame(df)
        return np.clip(self.pipeline_.predict_proba(X)[:, 1], 0.0, 1.0)


class TreeBreachClassifier:
    """Learned SLA breach classifier with causal burst + OOF target encodings & recency weighting."""

    def __init__(
        self,
        estimator_name: str,
        random_seed: int = 42,
        max_train_rows: int | None = None,
        calibrate: bool = False,
        use_oof_encodings: bool = True,
        recency_decay_per_day: float = 0.004,
    ) -> None:
        self.estimator_name = estimator_name
        self.random_seed = random_seed
        self.max_train_rows = max_train_rows
        self.calibrate = calibrate
        self.use_oof_encodings = use_oof_encodings
        self.recency_decay_per_day = recency_decay_per_day
        self.transformer = TabularFeatureTransformer(
            include_member1_categories=True,
            include_sla_hours_feature=True,
            include_burst_features=True,
        )
        self.oof_encoder_: OOFTargetEncoder | None = None
        self.model_: Any = None
        self.calibrator_: IsotonicRegression | None = None

    def _build_estimator(self) -> Any:
        if self.estimator_name == "hgbc":
            return HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=50,
                l2_regularization=1.0,
                categorical_features=self.transformer.categorical_mask_,
                random_state=self.random_seed,
            )
        if self.estimator_name == "xgboost":
            return XGBClassifier(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=9,
                min_child_weight=60,
                reg_lambda=10.0,
                subsample=0.85,
                colsample_bytree=0.8,
                max_bin=512,
                eval_metric="logloss",
                tree_method="hist",
                enable_categorical=True,
                random_state=self.random_seed,
                n_jobs=4,
            )
        if self.estimator_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=40,
                max_depth=12,
                min_samples_leaf=25,
                random_state=self.random_seed,
                n_jobs=1,
            )
        raise ValueError(f"Unsupported classifier estimator_name: {self.estimator_name}")

    def _prepare_oof_source(self, df: pd.DataFrame) -> pd.DataFrame:
        tdf = extract_time_features(df)
        work = df.copy()
        work["reg_hour"] = tdf["reg_hour"]
        work["reg_dayofweek"] = tdf["reg_dayofweek"]
        return work

    def _transform_X(
        self,
        df: pd.DataFrame,
        type_col: str,
        subtype_col: str,
        extra_numeric_df: pd.DataFrame | None,
    ) -> Any:
        if self.estimator_name == "xgboost":
            return self.transformer.transform_dataframe_categorical(
                df,
                type_col=type_col,
                subtype_col=subtype_col,
                extra_numeric_df=extra_numeric_df,
            )
        return self.transformer.transform(
            df,
            type_col=type_col,
            subtype_col=subtype_col,
            extra_numeric_df=extra_numeric_df,
        )

    def _compute_weights(self, df: pd.DataFrame) -> np.ndarray | None:
        if self.recency_decay_per_day <= 0 or "complaint_date" not in df.columns or len(df) <= 10:
            return None
        dates = pd.to_datetime(df["complaint_date"], errors="coerce")
        if not dates.notna().all():
            return None
        days = (dates - dates.min()).dt.days.to_numpy(dtype=np.float32)
        return np.exp(self.recency_decay_per_day * (days - days.max()))

    def fit(
        self,
        df: pd.DataFrame,
        y: np.ndarray,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
    ) -> "TreeBreachClassifier":
        fit_df = df
        fit_y = y
        if self.max_train_rows and len(df) > self.max_train_rows:
            rng = np.random.default_rng(self.random_seed)
            idx = np.sort(rng.choice(len(df), size=self.max_train_rows, replace=False))
            fit_df = df.iloc[idx]
            fit_y = y[idx]

        specs = [
            ("enc_sec_seg", ["section_name", "segment_rural_urban"], 20.0),
            ("enc_sec_type", ["section_name", type_col], 20.0),
            ("enc_subdiv_type", ["sub_division_name", type_col, "segment_rural_urban"], 20.0),
            ("enc_sec_hour", ["section_name", "reg_hour"], 20.0),
            ("enc_sec_dow", ["section_name", "reg_dayofweek"], 20.0),
            ("enc_cat_seg", ["category", "segment_rural_urban"], 20.0),
            ("enc_src_type", ["source", type_col], 20.0),
        ]

        if self.calibrate and len(fit_df) >= 2000:
            cutoff = int(len(fit_df) * 0.85)
            core_df, cal_df = fit_df.iloc[:cutoff], fit_df.iloc[cutoff:]
            core_y, cal_y = fit_y[:cutoff], fit_y[cutoff:]
            extra_core: pd.DataFrame | None = None
            extra_cal: pd.DataFrame | None = None
            if self.use_oof_encodings:
                self.oof_encoder_ = OOFTargetEncoder(group_specs=specs, n_splits=5)
                extra_core = self.oof_encoder_.fit_transform(self._prepare_oof_source(core_df), core_y)
                extra_cal = self.oof_encoder_.transform(self._prepare_oof_source(cal_df))

            self.transformer.fit(
                core_df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_core
            )
            X_core = self._transform_X(core_df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_core)
            X_cal = self._transform_X(cal_df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_cal)

            self.model_ = self._build_estimator()
            self.model_.fit(X_core, core_y, sample_weight=self._compute_weights(core_df))
            raw_cal_prob = self.model_.predict_proba(X_cal)[:, 1]
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip")
            self.calibrator_.fit(raw_cal_prob, cal_y)
        else:
            extra_num: pd.DataFrame | None = None
            if self.use_oof_encodings:
                self.oof_encoder_ = OOFTargetEncoder(group_specs=specs, n_splits=5)
                extra_num = self.oof_encoder_.fit_transform(self._prepare_oof_source(fit_df), fit_y)

            self.transformer.fit(
                fit_df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_num
            )
            X = self._transform_X(fit_df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_num)
            self.model_ = self._build_estimator()
            self.model_.fit(X, fit_y, sample_weight=self._compute_weights(fit_df))
            self.calibrator_ = None

        return self

    def predict_proba(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Classifier must be fitted before predict_proba().")
        extra_num = (
            self.oof_encoder_.transform(self._prepare_oof_source(df))
            if self.oof_encoder_ is not None
            else None
        )
        X = self._transform_X(
            df, type_col=type_col, subtype_col=subtype_col, extra_numeric_df=extra_num
        )
        raw_prob = self.model_.predict_proba(X)[:, 1]
        if self.calibrator_ is not None:
            return np.clip(self.calibrator_.predict(raw_prob), 0.0, 1.0)
        return np.clip(raw_prob, 0.0, 1.0)


class BlendedBreachClassifier:
    """Soft-voting probability blend of multiple trained SLA breach classifiers."""

    def __init__(
        self,
        models: list[TreeBreachClassifier],
        weights: list[float] | None = None,
    ) -> None:
        if not models:
            raise ValueError("BlendedBreachClassifier requires at least one model.")
        self.models = models
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            total = sum(weights)
            self.weights = [float(w) / total for w in weights]

    def predict_proba(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
    ) -> np.ndarray:
        blended = np.zeros(len(df), dtype=np.float64)
        for model, w in zip(self.models, self.weights):
            blended += w * model.predict_proba(df, type_col=type_col, subtype_col=subtype_col)
        return np.clip(blended, 0.0, 1.0)
