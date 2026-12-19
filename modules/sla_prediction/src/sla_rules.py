"""Authoritative SLA Response-Time Rules loader and lookup engine (Member 3).

Requirements upheld:
1. Reads the supplied Response-time Rules file without changing its original contents.
2. Normalizes category/subcategory/segment strings carefully for matching while preserving original labels.
3. Detects duplicate rules and conflicting deadlines for the same lookup key.
4. Preserves original units (`Hrs`, `days`, `working days`).
5. Never converts `working days` to ordinary 24-hour calendar days without an explicit working calendar.
6. Handles missing and ambiguous matches explicitly; never fabricates a deadline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml


def _norm_text(val: str | None) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val).strip().lower())


def parse_period_string(period: str | None) -> tuple[float | None, str | None, bool, float | None]:
    """Parse a period string like '6 Hrs', '15 days', or '30 working days'.

    Returns:
        (numeric_value, original_unit, is_working_days, calendar_hours_or_none)
    """
    if period is None or pd.isna(period):
        return None, None, False, None
    raw = str(period).strip()
    if not raw:
        return None, None, False, None

    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(.+?)\s*$", raw)
    if not match:
        return None, raw, False, None

    value = float(match.group(1))
    unit_raw = re.sub(r"\s+", " ", match.group(2).strip())
    unit_low = unit_raw.lower()

    if "working" in unit_low and "day" in unit_low:
        # Non-negotiable rule: do NOT convert working days to 24-hour days without a working calendar.
        return value, unit_raw, True, None
    if unit_low in {"hr", "hrs", "hour", "hours"}:
        return value, unit_raw, False, value
    if unit_low in {"day", "days"}:
        return value, unit_raw, False, value * 24.0
    if unit_low in {"min", "mins", "minute", "minutes"}:
        return value, unit_raw, False, value / 60.0

    return value, unit_raw, False, None


@dataclass(frozen=True)
class ParsedRuleEntry:
    rule_key: str
    section_header: str
    description_of_complaint: str
    specified_period: str
    numeric_value: float | None
    unit: str | None
    is_working_days: bool
    calendar_hours: float | None
    row_index: int


@dataclass(frozen=True)
class RuleLookupResult:
    sla_rule_match_status: str  # "matched" | "missing" | "ambiguous"
    applicable_sla_value: float | None
    applicable_sla_unit: str | None
    applicable_sla_hours: float | None
    requires_working_calendar: bool
    matched_rule_key: str | None
    rule_reference: str | None
    rule_version: str
    candidate_periods: list[str] = field(default_factory=list)
    notes: str | None = None


class SLARuleEngine:
    """Loads official OERC response_time_rules and resolves lookup keys transparently."""

    def __init__(
        self,
        canonical_rules: dict[str, ParsedRuleEntry],
        taxonomy_mappings: list[dict[str, Any]],
        rule_version: str,
        duplicate_warnings: list[str],
        conflict_warnings: list[str],
        comparison_convention: str = "strict_greater_than",
    ) -> None:
        self.canonical_rules = canonical_rules
        self.taxonomy_mappings = taxonomy_mappings
        self.rule_version = rule_version
        self.duplicate_warnings = duplicate_warnings
        self.conflict_warnings = conflict_warnings
        self.comparison_convention = comparison_convention

    @classmethod
    def from_files(cls, rules_path: Path, mapping_yaml_path: Path) -> "SLARuleEngine":
        """Load raw `response_time_rules` (.parquet or .csv) + explicit YAML taxonomy mapping."""
        if not rules_path.exists():
            raise FileNotFoundError(f"SLA rules file not found: {rules_path}")
        if not mapping_yaml_path.exists():
            raise FileNotFoundError(f"SLA mapping config not found: {mapping_yaml_path}")

        if rules_path.suffix.lower() == ".parquet":
            con = duckdb.connect()
            raw_df = con.execute(f"SELECT * FROM '{rules_path.as_posix()}'").fetchdf()
        else:
            raw_df = pd.read_csv(rules_path)

        with mapping_yaml_path.open("r", encoding="utf-8") as f:
            mapping_cfg = yaml.safe_load(f)

        rule_version = str(mapping_cfg.get("rule_version", "oerc-response-time-rules-v1"))
        comparison_convention = str(mapping_cfg.get("comparison_convention", "strict_greater_than"))

        # Parse hierarchical raw OERC table without modifying the source file
        parsed_rows: list[dict[str, Any]] = []
        current_section = ""
        for idx, row in raw_df.iterrows():
            desc = "" if pd.isna(row["description_of_complaint"]) else str(row["description_of_complaint"]).strip()
            period = None if pd.isna(row["specified_period"]) else str(row["specified_period"]).strip()

            if idx == 0 and _norm_text(desc) == "description of complaint":
                continue
            if period is None or period == "":
                current_section = desc
                continue
            parsed_rows.append(
                {
                    "row_index": int(idx),
                    "section_header": current_section,
                    "description_of_complaint": desc,
                    "specified_period": period,
                }
            )

        canonical_rules: dict[str, ParsedRuleEntry] = {}
        duplicate_warnings: list[str] = []
        conflict_warnings: list[str] = []

        # Detect duplicate raw entries
        seen_raw: dict[tuple[str, str], list[int]] = {}
        for pr in parsed_rows:
            k = (_norm_text(pr["section_header"]), _norm_text(pr["description_of_complaint"]))
            seen_raw.setdefault(k, []).append(pr["row_index"])
        for k, idxs in seen_raw.items():
            if len(idxs) > 1:
                duplicate_warnings.append(f"Duplicate rule description in raw table {k} at rows {idxs}")

        for rule_key, spec in mapping_cfg.get("canonical_rules", {}).items():
            sec_pat = _norm_text(spec["section_pattern"])
            desc_pat = _norm_text(spec["description_pattern"])
            matches = [
                pr
                for pr in parsed_rows
                if sec_pat in _norm_text(pr["section_header"])
                and desc_pat in _norm_text(pr["description_of_complaint"])
            ]
            if not matches:
                raise ValueError(
                    f"Canonical rule '{rule_key}' did not match any row in {rules_path}"
                )
            if len(matches) > 1:
                periods = {m["specified_period"] for m in matches}
                if len(periods) > 1:
                    conflict_warnings.append(
                        f"Conflicting periods for canonical key '{rule_key}': {periods}"
                    )
                else:
                    duplicate_warnings.append(
                        f"Duplicate matching rows for canonical key '{rule_key}'"
                    )
            chosen = matches[0]
            val, unit, is_wd, cal_hrs = parse_period_string(chosen["specified_period"])
            canonical_rules[rule_key] = ParsedRuleEntry(
                rule_key=rule_key,
                section_header=chosen["section_header"],
                description_of_complaint=chosen["description_of_complaint"],
                specified_period=chosen["specified_period"],
                numeric_value=val,
                unit=unit,
                is_working_days=is_wd,
                calendar_hours=cal_hrs,
                row_index=chosen["row_index"],
            )

        # Audit mapping entries for duplicate keys & ambiguous rules
        seen_mapping_keys: set[tuple[str, str, str]] = set()
        for entry in mapping_cfg.get("taxonomy_mappings", []):
            mk = (
                _norm_text(entry.get("complaint_type")),
                _norm_text(entry.get("complaint_sub_type")),
                _norm_text(entry.get("segment_rural_urban")),
            )
            if mk in seen_mapping_keys:
                duplicate_warnings.append(f"Duplicate taxonomy mapping key: {mk}")
            seen_mapping_keys.add(mk)
            cands = entry.get("candidate_rules", [])
            if len(cands) > 1:
                periods = [canonical_rules[c].specified_period for c in cands if c in canonical_rules]
                conflict_warnings.append(
                    f"Ambiguous/conflicting deadlines for {mk}: {periods}"
                )

        return cls(
            canonical_rules=canonical_rules,
            taxonomy_mappings=mapping_cfg.get("taxonomy_mappings", []),
            rule_version=rule_version,
            duplicate_warnings=duplicate_warnings,
            conflict_warnings=conflict_warnings,
            comparison_convention=comparison_convention,
        )

    @classmethod
    def from_structured_rules(
        cls,
        rules_df: pd.DataFrame,
        rule_version: str = "custom-structured-rules-v1",
        comparison_convention: str = "strict_greater_than",
    ) -> "SLARuleEngine":
        """Build an engine directly from a structured DataFrame for unit tests or custom tables.

        Expected columns: `complaint_type`, `complaint_sub_type` (optional/nullable),
        `segment_rural_urban` (optional/nullable), `specified_period`.
        """
        canonical_rules: dict[str, ParsedRuleEntry] = {}
        grouped: dict[tuple[str, str, str], list[str]] = {}
        duplicate_warnings: list[str] = []
        conflict_warnings: list[str] = []

        for idx, row in rules_df.iterrows():
            ctype = None if pd.isna(row.get("complaint_type")) else str(row.get("complaint_type")).strip()
            csub = None if pd.isna(row.get("complaint_sub_type")) else str(row.get("complaint_sub_type")).strip()
            seg = None if pd.isna(row.get("segment_rural_urban")) else str(row.get("segment_rural_urban")).strip()
            period = None if pd.isna(row.get("specified_period")) else str(row.get("specified_period")).strip()
            if not ctype or not period:
                continue

            key = (_norm_text(ctype), _norm_text(csub), _norm_text(seg))
            rule_key = f"structured__{idx}"
            val, unit, is_wd, cal_hrs = parse_period_string(period)
            canonical_rules[rule_key] = ParsedRuleEntry(
                rule_key=rule_key,
                section_header=ctype,
                description_of_complaint=f"{ctype} / {csub or '*'} / {seg or '*'}",
                specified_period=period,
                numeric_value=val,
                unit=unit,
                is_working_days=is_wd,
                calendar_hours=cal_hrs,
                row_index=int(idx),
            )
            grouped.setdefault(key, []).append(rule_key)

        taxonomy_mappings: list[dict[str, Any]] = []
        for (k_type, k_sub, k_seg), rkeys in grouped.items():
            distinct_periods = {
                (canonical_rules[rk].numeric_value, _norm_text(canonical_rules[rk].unit))
                for rk in rkeys
            }
            if len(rkeys) > 1 and len(distinct_periods) == 1:
                duplicate_warnings.append(f"Duplicate rule for {(k_type, k_sub, k_seg)}")
                # Deduplicate identical periods while recording the warning
                dedup_keys = [rkeys[0]]
            elif len(distinct_periods) > 1:
                conflict_warnings.append(
                    f"Conflicting deadlines for {(k_type, k_sub, k_seg)}: "
                    f"{[canonical_rules[rk].specified_period for rk in rkeys]}"
                )
                dedup_keys = rkeys
            else:
                dedup_keys = rkeys

            taxonomy_mappings.append(
                {
                    "complaint_type": k_type,
                    "complaint_sub_type": k_sub or None,
                    "segment_rural_urban": k_seg.upper() if k_seg else None,
                    "candidate_rules": dedup_keys,
                    "notes": "Loaded from structured rule table.",
                }
            )

        return cls(
            canonical_rules=canonical_rules,
            taxonomy_mappings=taxonomy_mappings,
            rule_version=rule_version,
            duplicate_warnings=duplicate_warnings,
            conflict_warnings=conflict_warnings,
            comparison_convention=comparison_convention,
        )

    def lookup(
        self,
        complaint_type: str | None,
        complaint_sub_type: str | None = None,
        segment_rural_urban: str | None = None,
    ) -> RuleLookupResult:
        """Look up the applicable SLA rule for a complaint without fabricating missing/ambiguous rules."""
        nt = _norm_text(complaint_type)
        ns = _norm_text(complaint_sub_type)
        nseg = _norm_text(segment_rural_urban)

        if not nt:
            return RuleLookupResult(
                sla_rule_match_status="missing",
                applicable_sla_value=None,
                applicable_sla_unit=None,
                applicable_sla_hours=None,
                requires_working_calendar=False,
                matched_rule_key=None,
                rule_reference=None,
                rule_version=self.rule_version,
                notes="Missing complaint_type; cannot look up SLA rule.",
            )

        # Score specificity: exact (type, subtype, segment) > (type, subtype, *) > (type, *, segment) > (type, *, *)
        best_score = -1
        best_entry: dict[str, Any] | None = None
        for entry in self.taxonomy_mappings:
            if _norm_text(entry.get("complaint_type")) != nt:
                continue
            esub = _norm_text(entry.get("complaint_sub_type"))
            eseg = _norm_text(entry.get("segment_rural_urban"))

            if esub and esub != ns:
                continue
            if eseg and eseg != nseg:
                continue

            score = (4 if esub else 0) + (2 if eseg else 0) + 1
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is None:
            return RuleLookupResult(
                sla_rule_match_status="missing",
                applicable_sla_value=None,
                applicable_sla_unit=None,
                applicable_sla_hours=None,
                requires_working_calendar=False,
                matched_rule_key=None,
                rule_reference=None,
                rule_version=self.rule_version,
                notes="No matching rule entry in official response-time rules.",
            )

        cands = best_entry.get("candidate_rules", [])
        if not cands:
            return RuleLookupResult(
                sla_rule_match_status="missing",
                applicable_sla_value=None,
                applicable_sla_unit=None,
                applicable_sla_hours=None,
                requires_working_calendar=False,
                matched_rule_key=None,
                rule_reference=None,
                rule_version=self.rule_version,
                notes=best_entry.get("notes"),
            )

        if len(cands) > 1:
            periods = [self.canonical_rules[c].specified_period for c in cands]
            return RuleLookupResult(
                sla_rule_match_status="ambiguous",
                applicable_sla_value=None,
                applicable_sla_unit=None,
                applicable_sla_hours=None,
                requires_working_calendar=any(self.canonical_rules[c].is_working_days for c in cands),
                matched_rule_key="|".join(cands),
                rule_reference=f"AMBIGUOUS ({', '.join(periods)}): {best_entry.get('notes', '')}".strip(),
                rule_version=self.rule_version,
                candidate_periods=periods,
                notes=best_entry.get("notes"),
            )

        rule = self.canonical_rules[cands[0]]
        return RuleLookupResult(
            sla_rule_match_status="matched",
            applicable_sla_value=rule.numeric_value,
            applicable_sla_unit=rule.unit,
            applicable_sla_hours=rule.calendar_hours,
            requires_working_calendar=rule.is_working_days,
            matched_rule_key=rule.rule_key,
            rule_reference=f"{rule.section_header} — {rule.description_of_complaint} ({rule.specified_period})",
            rule_version=self.rule_version,
            candidate_periods=[rule.specified_period],
            notes=best_entry.get("notes"),
        )

    def lookup_dataframe(
        self,
        df: pd.DataFrame,
        type_col: str = "complaint_type",
        subtype_col: str = "complaint_sub_type",
        segment_col: str = "segment_rural_urban",
    ) -> pd.DataFrame:
        """Vectorized-by-unique-key SLA rule lookup for a complaints DataFrame."""
        t_series = df[type_col] if type_col in df.columns else pd.Series([None] * len(df), index=df.index)
        s_series = df[subtype_col] if subtype_col in df.columns else pd.Series([None] * len(df), index=df.index)
        seg_series = df[segment_col] if segment_col in df.columns else pd.Series([None] * len(df), index=df.index)

        keys = list(
            zip(
                t_series.astype("object").where(t_series.notna(), None),
                s_series.astype("object").where(s_series.notna(), None),
                seg_series.astype("object").where(seg_series.notna(), None),
            )
        )
        cache: dict[tuple[Any, Any, Any], RuleLookupResult] = {}
        for k in set(keys):
            cache[k] = self.lookup(k[0], k[1], k[2])

        results = [cache[k] for k in keys]
        return pd.DataFrame(
            {
                "sla_rule_match_status": [r.sla_rule_match_status for r in results],
                "applicable_sla_value": [r.applicable_sla_value for r in results],
                "applicable_sla_unit": [r.applicable_sla_unit for r in results],
                "applicable_sla_hours": [r.applicable_sla_hours for r in results],
                "requires_working_calendar": [r.requires_working_calendar for r in results],
                "matched_rule_key": [r.matched_rule_key for r in results],
                "rule_reference": [r.rule_reference for r in results],
                "rule_version": [r.rule_version for r in results],
            },
            index=df.index,
        )

    def compute_breach_label(
        self,
        actual_resolution_hours: pd.Series,
        applicable_sla_hours: pd.Series,
        match_status: pd.Series,
    ) -> pd.Series:
        """Compute historical ground-truth SLA breach label (1/0/NaN) using exact rule semantics."""
        valid = (
            (match_status == "matched")
            & actual_resolution_hours.notna()
            & applicable_sla_hours.notna()
        )
        out = pd.Series(pd.NA, index=actual_resolution_hours.index, dtype="Int64")
        if self.comparison_convention == "strict_greater_than":
            breached = actual_resolution_hours > applicable_sla_hours
        else:
            breached = actual_resolution_hours >= applicable_sla_hours
        out.loc[valid] = breached.loc[valid].astype("int64")
        return out

