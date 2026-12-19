"""Leakage-safe feature engineering for Member 3 (Resolution Duration & SLA Breach)."""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder

from modules.sla_prediction.src.data_preprocessing import FORBIDDEN_OUTCOME_COLUMNS


INTAKE_CATEGORICAL_COLS = [
    "source",
    "circle_name",
    "division_name",
    "sub_division_name",
    "section_name",
    "segment_rural_urban",
    "category",
]

NUMERIC_TIME_COLS = [
    "reg_hour",
    "reg_dayofweek",
    "is_weekend",
    "is_night",
    "is_peak_evening",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

CAUSAL_BURST_COLS = [
    "sec_burst_1h",
    "sec_burst_6h",
    "sec_burst_24h",
    "sec_burst_7d",
    "sec_burst_30d",
    "subdiv_burst_6h",
    "div_burst_24h",
    "circle_burst_24h",
    "sec_mins_since_prev",
    "sec_burst_ratio_1h_24h",
    "sec_burst_ratio_24h_30d",
    "sec_share_of_div_24h",
]


def extract_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive stationary intraday & day-of-week features from complaint registration timestamp."""
    if "registration_ts" in df.columns:
        ts = pd.to_datetime(df["registration_ts"], errors="coerce")
    else:
        date_str = pd.to_datetime(df["complaint_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        time_str = df["complaint_time"].astype("string").str.strip()
        ts = pd.to_datetime(date_str + " " + time_str, errors="coerce")

    hour = ts.dt.hour.fillna(0).astype(np.float32)
    dow = ts.dt.dayofweek.fillna(0).astype(np.float32)

    out = pd.DataFrame(index=df.index)
    out["reg_hour"] = hour
    out["reg_dayofweek"] = dow
    out["is_weekend"] = (dow >= 5).astype(np.float32)
    out["is_night"] = ((hour >= 22) | (hour < 6)).astype(np.float32)
    out["is_peak_evening"] = ((hour >= 18) & (hour < 23)).astype(np.float32)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    return out


def compute_causal_burst_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking intake congestion features from `registration_ts` only.

    Uses zero target/outcome columns. Safe for training, validation, hidden test, and live intake.
    """
    if len(df) <= 1:
        zeros = np.zeros(len(df), dtype=np.float32)
        out = pd.DataFrame(
            {
                "sec_burst_1h": zeros,
                "sec_burst_6h": zeros,
                "sec_burst_24h": zeros,
                "sec_burst_7d": zeros,
                "sec_burst_30d": zeros,
                "subdiv_burst_6h": zeros,
                "div_burst_24h": zeros,
                "circle_burst_24h": zeros,
                "sec_mins_since_prev": np.full(len(df), 10080.0, dtype=np.float32),
                "sec_burst_ratio_1h_24h": np.ones(len(df), dtype=np.float32),
                "sec_burst_ratio_24h_30d": np.ones(len(df), dtype=np.float32),
                "sec_share_of_div_24h": np.ones(len(df), dtype=np.float32),
            },
            index=df.index,
        )
        return out

    if "registration_ts" in df.columns:
        reg_ts = pd.to_datetime(df["registration_ts"], errors="coerce")
    else:
        date_str = pd.to_datetime(df["complaint_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        time_str = df["complaint_time"].astype("string").str.strip()
        reg_ts = pd.to_datetime(date_str + " " + time_str, errors="coerce")

    if getattr(reg_ts.dt, "tz", None) is not None:
        reg_naive = reg_ts.dt.tz_localize(None)
    else:
        reg_naive = reg_ts

    work = pd.DataFrame(
        {
            "_row_idx": np.arange(len(df), dtype=np.int64),
            "reg_naive": reg_naive.fillna(pd.Timestamp("2025-04-01")).values,
            "section_name": (
                df["section_name"].astype(str).values if "section_name" in df.columns else ["UNKNOWN"] * len(df)
            ),
            "sub_division_name": (
                df["sub_division_name"].astype(str).values if "sub_division_name" in df.columns else ["UNKNOWN"] * len(df)
            ),
            "division_name": (
                df["division_name"].astype(str).values if "division_name" in df.columns else ["UNKNOWN"] * len(df)
            ),
            "circle_name": (
                df["circle_name"].astype(str).values if "circle_name" in df.columns else ["UNKNOWN"] * len(df)
            ),
        }
    )

    con = duckdb.connect()
    con.register("intake_tbl", work)
    res = con.execute(
        """
        SELECT
            _row_idx,
            COUNT(*) OVER (PARTITION BY section_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND CURRENT ROW) - 1 AS sec_burst_1h,
            COUNT(*) OVER (PARTITION BY section_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 6 HOURS PRECEDING AND CURRENT ROW) - 1 AS sec_burst_6h,
            COUNT(*) OVER (PARTITION BY section_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 24 HOURS PRECEDING AND CURRENT ROW) - 1 AS sec_burst_24h,
            COUNT(*) OVER (PARTITION BY section_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW) - 1 AS sec_burst_7d,
            COUNT(*) OVER (PARTITION BY section_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND CURRENT ROW) - 1 AS sec_burst_30d,
            COUNT(*) OVER (PARTITION BY sub_division_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 6 HOURS PRECEDING AND CURRENT ROW) - 1 AS subdiv_burst_6h,
            COUNT(*) OVER (PARTITION BY division_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 24 HOURS PRECEDING AND CURRENT ROW) - 1 AS div_burst_24h,
            COUNT(*) OVER (PARTITION BY circle_name ORDER BY reg_naive RANGE BETWEEN INTERVAL 24 HOURS PRECEDING AND CURRENT ROW) - 1 AS circle_burst_24h,
            COALESCE(
                EXTRACT(EPOCH FROM (reg_naive - LAG(reg_naive) OVER (PARTITION BY section_name ORDER BY reg_naive, _row_idx))) / 60.0,
                10080.0
            ) AS sec_mins_since_prev
        FROM intake_tbl
        ORDER BY _row_idx
        """
    ).fetchdf()

    res.index = df.index
    out = res.drop(columns=["_row_idx"]).astype(np.float32)
    out["sec_burst_ratio_1h_24h"] = (out["sec_burst_1h"] + 1.0) / (out["sec_burst_24h"] / 24.0 + 1.0)
    out["sec_burst_ratio_24h_30d"] = (out["sec_burst_24h"] + 1.0) / (out["sec_burst_30d"] / 30.0 + 1.0)
    out["sec_share_of_div_24h"] = (out["sec_burst_24h"] + 1.0) / (out["div_burst_24h"] + 1.0)
    return out[CAUSAL_BURST_COLS]


@dataclass
class OOFTargetEncoder:
    """Fits smoothed out-of-fold target encodings strictly on training data."""

    group_specs: list[tuple[str, list[str], float]]
    n_splits: int = 5
    global_mean_: float = 0.0
    lookup_tables_: dict[str, pd.DataFrame] = field(default_factory=dict)

    def fit_transform(self, train_df: pd.DataFrame, y_train: np.ndarray) -> pd.DataFrame:
        self.global_mean_ = float(np.mean(y_train))
        self.lookup_tables_ = {}
        out = pd.DataFrame(index=train_df.index)

        n_rows = len(train_df)
        n_splits = min(self.n_splits, max(2, n_rows))
        kf = KFold(n_splits=n_splits, shuffle=False)

        tmp = train_df.copy().reset_index(drop=True)
        tmp["_y"] = np.asarray(y_train, dtype=np.float64)

        for feat_name, cols, smooth in self.group_specs:
            oof_vals = np.full(n_rows, self.global_mean_, dtype=np.float32)
            if all(c in tmp.columns for c in cols) and n_rows >= 4:
                for tr_idx, oof_idx in kf.split(tmp):
                    fold_tr = tmp.iloc[tr_idx]
                    stats = fold_tr.groupby(cols)["_y"].agg(["count", "mean"]).reset_index()
                    stats["enc"] = (
                        stats["count"] * stats["mean"] + smooth * self.global_mean_
                    ) / (stats["count"] + smooth)
                    merged = tmp.iloc[oof_idx][cols].merge(
                        stats[cols + ["enc"]], on=cols, how="left"
                    )
                    oof_vals[oof_idx] = (
                        merged["enc"].fillna(self.global_mean_).to_numpy(dtype=np.float32)
                    )

                full_stats = tmp.groupby(cols)["_y"].agg(["count", "mean"]).reset_index()
                full_stats["enc"] = (
                    full_stats["count"] * full_stats["mean"] + smooth * self.global_mean_
                ) / (full_stats["count"] + smooth)
                self.lookup_tables_[feat_name] = full_stats[cols + ["enc"]].copy()
            else:
                self.lookup_tables_[feat_name] = pd.DataFrame(columns=cols + ["enc"])

            out[feat_name] = oof_vals
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for feat_name, cols, _ in self.group_specs:
            tbl = self.lookup_tables_.get(feat_name)
            if tbl is not None and not tbl.empty and all(c in df.columns for c in cols):
                merged = df[cols].merge(tbl, on=cols, how="left")
                out[feat_name] = (
                    merged["enc"].fillna(self.global_mean_).to_numpy(dtype=np.float32)
                )
            else:
                out[feat_name] = np.full(len(df), self.global_mean_, dtype=np.float32)
        return out


def assert_no_leakage_columns(feature_names: list[str]) -> None:
    """Fail fast if any withheld outcome/target column appears in model features."""
    bad = [c for c in feature_names if c in FORBIDDEN_OUTCOME_COLUMNS]
    if bad:
        raise ValueError(f"Forbidden outcome/leakage columns detected in features: {bad}")


@dataclass
class TabularFeatureTransformer:
    """Fits categorical encodings strictly on training data and outputs model-ready arrays."""

    include_member1_categories: bool = True
    include_sla_hours_feature: bool = False
    include_burst_features: bool = True
    extra_numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] | None = None
    numeric_cols: list[str] | None = None
    encoder: OrdinalEncoder | None = None
    feature_names_: list[str] | None = None
    categorical_mask_: list[bool] | None = None

    def _build_raw_frame(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
        extra_numeric_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        time_df = extract_time_features(df)
        parts: list[pd.DataFrame] = [time_df]

        if self.include_burst_features:
            if all(c in df.columns for c in CAUSAL_BURST_COLS):
                parts.append(df[CAUSAL_BURST_COLS].astype(np.float32))
            else:
                parts.append(compute_causal_burst_features(df))

        cat_data: dict[str, pd.Series] = {}
        for c in INTAKE_CATEGORICAL_COLS:
            if c in df.columns:
                cat_data[c] = df[c].astype("string").fillna("UNKNOWN").replace("", "UNKNOWN")
            else:
                cat_data[c] = pd.Series("UNKNOWN", index=df.index, dtype="string")

        if self.include_member1_categories:
            ct = (
                df[type_col].astype("string").fillna("UNKNOWN").replace("", "UNKNOWN")
                if type_col in df.columns
                else pd.Series("UNKNOWN", index=df.index, dtype="string")
            )
            cs = (
                df[subtype_col].astype("string").fillna("UNKNOWN").replace("", "UNKNOWN")
                if subtype_col in df.columns
                else pd.Series("UNKNOWN", index=df.index, dtype="string")
            )
            cat_data["complaint_type"] = ct
            cat_data["complaint_sub_type"] = cs
            cat_data["type_x_segment"] = ct + "||" + cat_data["segment_rural_urban"]

        parts.append(pd.DataFrame(cat_data, index=df.index))

        if self.include_sla_hours_feature:
            sla_h = (
                pd.to_numeric(df["applicable_sla_hours"], errors="coerce").fillna(-1.0)
                if "applicable_sla_hours" in df.columns
                else pd.Series(-1.0, index=df.index, dtype=np.float32)
            )
            parts.append(pd.DataFrame({"applicable_sla_hours": sla_h.astype(np.float32)}, index=df.index))

        if extra_numeric_df is not None and not extra_numeric_df.empty:
            parts.append(extra_numeric_df.astype(np.float32))

        raw = pd.concat(parts, axis=1)
        assert_no_leakage_columns(list(raw.columns))
        return raw

    def fit(
        self,
        train_df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
        extra_numeric_df: pd.DataFrame | None = None,
    ) -> "TabularFeatureTransformer":
        raw = self._build_raw_frame(
            train_df,
            type_col=type_col,
            subtype_col=subtype_col,
            extra_numeric_df=extra_numeric_df,
        )
        cat_cols = list(INTAKE_CATEGORICAL_COLS)
        if self.include_member1_categories:
            cat_cols.extend(["complaint_type", "complaint_sub_type", "type_x_segment"])

        num_cols = list(NUMERIC_TIME_COLS)
        if self.include_burst_features:
            num_cols.extend(CAUSAL_BURST_COLS)
        if self.include_sla_hours_feature:
            num_cols.append("applicable_sla_hours")
        if extra_numeric_df is not None and not extra_numeric_df.empty:
            self.extra_numeric_cols = list(extra_numeric_df.columns)
            num_cols.extend(self.extra_numeric_cols)

        self.categorical_cols = cat_cols
        self.numeric_cols = num_cols
        self.encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
            dtype=np.float32,
        )
        self.encoder.fit(raw[cat_cols].astype(str))
        self.feature_names_ = num_cols + cat_cols
        self.categorical_mask_ = [False] * len(num_cols) + [True] * len(cat_cols)
        assert_no_leakage_columns(self.feature_names_)
        return self

    def transform(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
        extra_numeric_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        if self.encoder is None or self.categorical_cols is None or self.numeric_cols is None:
            raise RuntimeError("TabularFeatureTransformer must be fitted before transform().")
        raw = self._build_raw_frame(
            df,
            type_col=type_col,
            subtype_col=subtype_col,
            extra_numeric_df=extra_numeric_df,
        )
        num_arr = raw[self.numeric_cols].to_numpy(dtype=np.float32)
        cat_arr = self.encoder.transform(raw[self.categorical_cols].astype(str)).astype(np.float32)
        return np.hstack([num_arr, cat_arr])

    def transform_dataframe_categorical(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
        extra_numeric_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Return DataFrame with numeric floats and pandas Categorical columns (for XGBoost native categoricals)."""
        if self.encoder is None or self.categorical_cols is None or self.numeric_cols is None:
            raise RuntimeError("TabularFeatureTransformer must be fitted before transform().")
        raw = self._build_raw_frame(
            df,
            type_col=type_col,
            subtype_col=subtype_col,
            extra_numeric_df=extra_numeric_df,
        )
        out = pd.DataFrame(index=df.index)
        for col in self.numeric_cols:
            out[col] = raw[col].astype(np.float32)
        for idx, col in enumerate(self.categorical_cols):
            cats = list(self.encoder.categories_[idx])
            out[col] = pd.Categorical(raw[col].astype(str), categories=cats)
        return out

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
        extra_numeric_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        return self.fit(
            train_df,
            type_col=type_col,
            subtype_col=subtype_col,
            extra_numeric_df=extra_numeric_df,
        ).transform(
            train_df,
            type_col=type_col,
            subtype_col=subtype_col,
            extra_numeric_df=extra_numeric_df,
        )
