"""High-Frequency Checks (HFCs) inspired by World Bank DIME and IPA field audits.

Includes:
  - Exact duplicate IDs and O(n) response-fingerprint cloning detection.
  - Interview duration speeders & abandoned-interview outliers (safe for MAD=0).
  - Straightlining / flatlining across Likert or matrix battery questions.
  - Safe declarative LogicRule engine (zero Python eval()/exec()).
  - Univariate numeric outlier screening (Tukey 1.5*IQR + robust Modified Z-score).
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

from surveyaudit.config import DEFAULT_SENTINELS, LogicRule, SurveyConfig
from surveyaudit.missingness import sentinel_mask
from surveyaudit.results import CheckResult
from surveyaudit.stats_utils import robust_modified_z


def _canonicalize_for_fingerprint(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize strings, floats, and NaNs on a copy for consistent row hashing."""
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            out[col] = s.round(6)
        elif (
            pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
        ):
            norm = s.where(s.isna(), s.astype(str).str.strip().str.lower())
            out[col] = norm
        else:
            out[col] = s
    return out


def duplicate_fingerprint_mask(df: pd.DataFrame, exclude_cols: set[str]) -> pd.Series:
    """Return boolean mask marking ALL rows sharing an identical substantive fingerprint."""
    keep_cols = [c for c in df.columns if c not in exclude_cols]
    if not keep_cols or len(df) == 0:
        return pd.Series(False, index=df.index)

    canon = _canonicalize_for_fingerprint(df[keep_cols])
    hashes = hash_pandas_object(canon, index=False)
    # Only flag rows that are not completely empty
    non_empty = canon.notna().any(axis=1)
    dup = hashes.duplicated(keep=False) & non_empty
    return dup


def audit_duplicates(
    df: pd.DataFrame,
    id_col: str | None = None,
    exclude_from_fingerprint: set[str] | None = None,
) -> CheckResult:
    """Detect exact duplicate IDs and cloned/copied response fingerprints."""
    if len(df) == 0:
        return CheckResult(
            name="duplicates",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary="Dataset is empty; duplicate audit skipped.",
        )

    dup_id_mask = pd.Series(False, index=df.index)
    if id_col and id_col in df.columns:
        id_s = df[id_col]
        norm_id = id_s.where(id_s.isna(), id_s.astype(str).str.strip().str.lower())
        dup_id_mask = norm_id.notna() & norm_id.duplicated(keep=False)

    excl = set(exclude_from_fingerprint or set())
    if id_col:
        excl.add(id_col)
    dup_fp_mask = duplicate_fingerprint_mask(df, exclude_cols=excl)

    # Cloned rows have DIFFERENT IDs (or no ID col) yet identical substantive answers
    cloned_mask = dup_fp_mask & ~dup_id_mask
    combined_mask = dup_id_mask | dup_fp_mask

    n_rows = len(df)
    n_dup_id = int(dup_id_mask.sum())
    n_dup_fp = int(dup_fp_mask.sum())
    n_cloned = int(cloned_mask.sum())
    dup_rate = float(combined_mask.sum() / n_rows)

    notes: list[str] = [
        "Fingerprint hashing strips whitespace, lowercases text, rounds floats to 6 decimals, "
        "and excludes ID/timing/enumerator metadata so cloned interviews are caught even "
        "under a newly invented ID. On person-level rosters, identical answers can also "
        "represent siblings/twins within the same household — verify before removing."
    ]
    if n_dup_id == 0 and n_dup_fp == 0:
        status = "PASS"
    elif dup_rate >= 0.05 or n_cloned >= 10:
        status = "FAIL"
    else:
        status = "WARNING"

    score = round(max(0.0, 100.0 - dup_rate * 500.0), 2)
    summary = (
        f"Found {n_dup_id} duplicate-ID row(s) and {n_dup_fp} identical-response fingerprint "
        f"row(s) ({n_cloned} suspected clones under distinct IDs)."
    )

    return CheckResult(
        name="duplicates",
        category="High-Frequency Checks",
        status=status,
        score=score,
        summary=summary,
        metrics={
            "n_rows": n_rows,
            "duplicate_id_rows": n_dup_id,
            "duplicate_fingerprint_rows": n_dup_fp,
            "suspected_clone_rows": n_cloned,
            "duplicate_rate_pct": round(100.0 * dup_rate, 2),
        },
        flagged_indices=list(df.index[combined_mask]),
        notes=notes,
    )


def audit_duration(
    df: pd.DataFrame,
    duration_col: str | None = None,
    start_time_col: str | None = None,
    end_time_col: str | None = None,
    min_duration_minutes: float | None = None,
) -> CheckResult:
    """Detect impossibly fast ('speeders'), negative, or extremely long interviews."""
    dur: pd.Series | None = None
    source_desc = ""

    if duration_col and duration_col in df.columns:
        dur = pd.to_numeric(df[duration_col], errors="coerce")
        source_desc = duration_col
    elif start_time_col and end_time_col and start_time_col in df.columns and end_time_col in df:
        t0 = pd.to_datetime(df[start_time_col], errors="coerce")
        t1 = pd.to_datetime(df[end_time_col], errors="coerce")
        dur = (t1 - t0).dt.total_seconds() / 60.0
        source_desc = f"{end_time_col} - {start_time_col} (minutes)"

    if dur is None:
        return CheckResult(
            name="interview_duration",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary="No duration column or start/end timestamp pair was configured.",
        )

    valid_mask = dur.notna() & np.isfinite(dur.to_numpy(dtype=float, na_value=np.nan))
    if valid_mask.sum() == 0:
        return CheckResult(
            name="interview_duration",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary=f"Duration source '{source_desc}' contained no valid numeric durations.",
        )

    neg_zero_mask = valid_mask & (dur <= 0.0)
    pos_mask = valid_mask & (dur > 0.0)
    pos_vals = dur.loc[pos_mask].to_numpy(dtype=float)

    notes: list[str] = []
    if pos_vals.size == 0:
        return CheckResult(
            name="interview_duration",
            category="High-Frequency Checks",
            status="FAIL",
            score=0.0,
            summary="All observed interview durations are zero or negative.",
            metrics={"n_negative_or_zero": int(neg_zero_mask.sum())},
            flagged_indices=list(df.index[neg_zero_mask]),
        )

    med = float(np.median(pos_vals))
    if med > 300.0 and min_duration_minutes is None:
        notes.append(
            f"Median duration is {med:.1f} — confirm units (looks like seconds rather than "
            "minutes)."
        )

    mz, mad = robust_modified_z(dur.loc[pos_mask].to_numpy(dtype=float))
    q1, q3 = float(np.percentile(pos_vals, 25)), float(np.percentile(pos_vals, 75))
    iqr = q3 - q1

    if mad == 0.0:
        notes.append("Duration MAD is 0 (over half of interviews share the exact same length).")

    # Speeders: explicit threshold if provided, else robust lower fence (never negative)
    speeder_mask = pd.Series(False, index=df.index)
    if min_duration_minutes is not None:
        speeder_mask = speeder_mask | (pos_mask & (dur < min_duration_minutes))
    if mad > 0.0:
        mz_flag = pd.Series(mz < -3.5, index=dur.loc[pos_mask].index).reindex(
            df.index, fill_value=False
        )
        speeder_mask = speeder_mask | (pos_mask & mz_flag)
    elif iqr > 0.0:
        low_fence = max(0.0, q1 - 1.5 * iqr)
        speeder_mask = speeder_mask | (pos_mask & (dur < low_fence))

    # Also catch very short relative interviews (< 25% of median) when no explicit cutoff exists
    if min_duration_minutes is None:
        speeder_mask = speeder_mask | (pos_mask & (dur < 0.25 * med))

    # Extreme long outliers (abandoned open forms)
    long_mask = pd.Series(False, index=df.index)
    if mad > 0.0:
        long_mask = pos_mask & pd.Series(mz > 3.5, index=dur.loc[pos_mask].index).reindex(
            df.index, fill_value=False
        )
    elif iqr > 0.0:
        long_mask = pos_mask & (dur > q3 + 1.5 * iqr)

    flagged_mask = neg_zero_mask | speeder_mask | long_mask
    n_valid = int(valid_mask.sum())
    n_neg = int(neg_zero_mask.sum())
    n_speed = int(speeder_mask.sum())
    n_long = int(long_mask.sum())
    flag_rate = float(flagged_mask.sum() / n_valid)

    if n_neg > 0 or n_speed / n_valid >= 0.05:
        status = "FAIL"
    elif flagged_mask.sum() > 0:
        status = "WARNING"
    else:
        status = "PASS"

    score = round(max(0.0, 100.0 - (n_neg / n_valid) * 400.0 - (n_speed / n_valid) * 300.0
                      - (n_long / n_valid) * 80.0), 2)
    summary = (
        f"Median duration is {med:.1f} ({source_desc}); flagged {n_neg} zero/negative, "
        f"{n_speed} speeder, and {n_long} unusually long interview(s)."
    )

    return CheckResult(
        name="interview_duration",
        category="High-Frequency Checks",
        status=status,
        score=score,
        summary=summary,
        metrics={
            "n_valid": n_valid,
            "median_duration": round(med, 2),
            "q1_duration": round(q1, 2),
            "q3_duration": round(q3, 2),
            "mad_duration": round(mad, 2),
            "n_negative_or_zero": n_neg,
            "n_speeders": n_speed,
            "n_long_outliers": n_long,
            "flagged_rate_pct": round(100.0 * flag_rate, 2),
        },
        flagged_indices=list(df.index[flagged_mask]),
        notes=notes,
    )


def straightlining_mask(
    df: pd.DataFrame, battery_cols: list[str], min_answered: int = 3
) -> pd.Series:
    """Flag rows giving the exact same response across >= `min_answered` battery items."""
    present = [c for c in battery_cols if c in df.columns]
    if len(present) < min_answered or len(df) == 0:
        return pd.Series(False, index=df.index)

    sub = df[present]
    n_answered = sub.notna().sum(axis=1)
    n_unique = sub.nunique(axis=1, dropna=True)
    return (n_answered >= min_answered) & (n_unique == 1)


def audit_straightlining(
    df: pd.DataFrame,
    battery_cols: list[str],
    min_answered: int = 3,
) -> CheckResult:
    """Detect flatlining/straightlining across Likert or matrix question batteries."""
    present = [c for c in battery_cols if c in df.columns]
    if len(present) < min_answered:
        return CheckResult(
            name="straightlining",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary=(
                f"Need at least {min_answered} valid battery columns to detect straightlining "
                f"(found {len(present)})."
            ),
        )

    sub = df[present]
    eligible = sub.notna().sum(axis=1) >= min_answered
    n_eligible = int(eligible.sum())
    if n_eligible == 0:
        return CheckResult(
            name="straightlining",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary="No rows answered enough battery items for straightlining analysis.",
        )

    mask = straightlining_mask(df, present, min_answered=min_answered)
    n_flag = int(mask.sum())
    rate = float(n_flag / n_eligible)

    if rate >= 0.15:
        status = "FAIL"
    elif rate >= 0.05:
        status = "WARNING"
    else:
        status = "PASS"

    score = round(max(0.0, 100.0 - rate * 300.0), 2)
    summary = (
        f"{n_flag} of {n_eligible} eligible rows ({100.0 * rate:.1f}%) gave identical answers "
        f"across all answered items in the {len(present)}-item battery."
    )

    return CheckResult(
        name="straightlining",
        category="High-Frequency Checks",
        status=status,
        score=score,
        summary=summary,
        metrics={
            "n_battery_cols": len(present),
            "n_eligible": n_eligible,
            "n_straightliners": n_flag,
            "straightline_rate_pct": round(100.0 * rate, 2),
        },
        flagged_indices=list(df.index[mask]),
        notes=[
            "Occasional straightlining can be genuine (e.g., strongly satisfied respondent); "
            "high rates concentrated in specific enumerators or speeders warrant review."
        ],
    )


_BIN_OPS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "gt": operator.gt,
    "ge": operator.ge,
    "lt": operator.lt,
    "le": operator.le,
}


def _eval_predicate(
    df: pd.DataFrame,
    col: str,
    op: str,
    value: Any = None,
    compare_col: str | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Safely evaluate one rule predicate without eval().

    Returns:
        (passed_mask, applicable_mask)
    """
    lhs = df[col]
    if op == "not_null":
        return lhs.notna(), pd.Series(True, index=df.index)
    if op == "is_null":
        return lhs.isna(), pd.Series(True, index=df.index)

    if compare_col is not None:
        rhs = df[compare_col]
        if op in ("gt", "ge", "lt", "le"):
            if pd.api.types.is_datetime64_any_dtype(lhs):
                lhs_num = pd.to_datetime(lhs, errors="coerce")
                rhs_num = pd.to_datetime(rhs, errors="coerce")
            else:
                lhs_num = pd.to_numeric(lhs, errors="coerce")
                rhs_num = pd.to_numeric(rhs, errors="coerce")
            applicable = lhs_num.notna() & rhs_num.notna()
            passed = applicable & _BIN_OPS[op](lhs_num, rhs_num)
        else:
            applicable = lhs.notna() & rhs.notna()
            passed = applicable & _BIN_OPS[op](lhs, rhs)
        return passed.fillna(False), applicable.fillna(False)

    if op == "in":
        applicable = lhs.notna()
        passed = applicable & lhs.isin(list(value))
        return passed.fillna(False), applicable.fillna(False)

    if op == "between":
        lo, hi = value
        lhs_num = pd.to_numeric(lhs, errors="coerce")
        applicable = lhs_num.notna()
        passed = applicable & (lhs_num >= lo) & (lhs_num <= hi)
        return passed.fillna(False), applicable.fillna(False)

    if op in ("gt", "ge", "lt", "le"):
        lhs_num = pd.to_numeric(lhs, errors="coerce")
        applicable = lhs_num.notna()
        passed = applicable & _BIN_OPS[op](lhs_num, value)
        return passed.fillna(False), applicable.fillna(False)

    applicable = lhs.notna()
    passed = applicable & _BIN_OPS[op](lhs, value)
    return passed.fillna(False), applicable.fillna(False)


def audit_logic_rules(df: pd.DataFrame, rules: list[LogicRule]) -> CheckResult:
    """Evaluate declarative consistency and range rules safely (zero eval())."""
    if not rules:
        return CheckResult(
            name="logic_rules",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary="No logical consistency or range rules were configured.",
        )

    rule_rows: list[dict[str, Any]] = []
    flagged_set: list[Any] = []
    total_violations = 0
    total_applicable = 0
    skipped_rules = 0

    for rule in rules:
        needed = [rule.column]
        if rule.compare_col:
            needed.append(rule.compare_col)
        if rule.when_col:
            needed.append(rule.when_col)
        if rule.when_compare_col:
            needed.append(rule.when_compare_col)

        missing_cols = [c for c in needed if c not in df.columns]
        if missing_cols:
            skipped_rules += 1
            rule_rows.append(
                {
                    "rule": rule.name,
                    "status": "SKIPPED",
                    "checked": 0,
                    "violations": 0,
                    "violation_pct": None,
                    "description": f"Missing column(s): {', '.join(missing_cols)}",
                }
            )
            continue

        if rule.when_col is not None and rule.when_op is not None:
            cond_pass, cond_app = _eval_predicate(
                df, rule.when_col, rule.when_op, rule.when_value, rule.when_compare_col
            )
            active = cond_pass & cond_app
        else:
            active = pd.Series(True, index=df.index)

        passed, applicable = _eval_predicate(
            df, rule.column, rule.op, rule.value, rule.compare_col
        )
        checked_mask = active & applicable
        viol_mask = checked_mask & ~passed

        n_checked = int(checked_mask.sum())
        n_viol = int(viol_mask.sum())
        pct = round(100.0 * n_viol / n_checked, 2) if n_checked > 0 else 0.0
        total_violations += n_viol
        total_applicable += n_checked
        flagged_set.extend(list(df.index[viol_mask]))

        rule_rows.append(
            {
                "rule": rule.name,
                "status": "PASS" if n_viol == 0 else "FAIL",
                "checked": n_checked,
                "violations": n_viol,
                "violation_pct": pct,
                "description": rule.description
                or (
                    f"{rule.column} {rule.op} "
                    f"{rule.compare_col if rule.compare_col is not None else rule.value}"
                ),
            }
        )

    if skipped_rules == len(rules):
        return CheckResult(
            name="logic_rules",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary="All configured logic rules referenced missing columns.",
            tables={"logic_rule_summary": rule_rows},
        )

    overall_rate = total_violations / total_applicable if total_applicable > 0 else 0.0
    if total_violations == 0:
        status = "PASS"
    elif overall_rate >= 0.03:
        status = "FAIL"
    else:
        status = "WARNING"

    score = round(max(0.0, 100.0 - overall_rate * 800.0), 2)
    unique_flagged = list(dict.fromkeys(flagged_set))
    n_failed_rules = sum(1 for r in rule_rows if r["status"] == "FAIL")
    summary = (
        f"{n_failed_rules} of {len(rules) - skipped_rules} active rule(s) had violations "
        f"({total_violations} total rule violations across {len(unique_flagged)} unique rows)."
    )

    return CheckResult(
        name="logic_rules",
        category="High-Frequency Checks",
        status=status,
        score=score,
        summary=summary,
        metrics={
            "n_rules": len(rules),
            "n_failed_rules": n_failed_rules,
            "total_violations": total_violations,
            "n_flagged_rows": len(unique_flagged),
        },
        tables={"logic_rule_summary": rule_rows},
        flagged_indices=unique_flagged,
        notes=[
            "Rules run via explicit safe operators — Python eval()/exec() is never used."
        ],
    )


def audit_numeric_outliers(
    df: pd.DataFrame,
    numeric_cols: list[str],
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS,
) -> CheckResult:
    """Screen numeric columns with both Tukey (1.5*IQR) and robust Modified Z-scores.

    Coded missing-value sentinels (e.g., -99, 999) are excluded before fitting
    fences or checking skewness so they do not distort median/MAD or block log10
    transformation of positive right-skewed magnitudes.
    """
    present = [c for c in numeric_cols if c in df.columns]
    if not present:
        return CheckResult(
            name="numeric_outliers",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary="No numeric audit columns were configured for outlier screening.",
        )

    rows: list[dict[str, Any]] = []
    flagged_indices: list[Any] = []
    notes: list[str] = [
        "Outliers are NOT automatically errors — genuine right-skewed income, landholding, "
        "or expenditure distributions naturally trigger upper Tukey fences. "
        "Verify extreme values against source records before dropping."
    ]
    outlier_rates: list[float] = []

    for col in present:
        smask = sentinel_mask(df[col], sentinels=sentinels)
        s = pd.to_numeric(df[col].mask(smask), errors="coerce")
        valid = s.dropna()
        valid = valid[np.isfinite(valid.to_numpy(dtype=float))]
        if len(valid) < 10:
            continue

        vals = valid.to_numpy(dtype=float)
        # Skew-aware transform: positive heavy-tailed magnitudes (income/expenditure) should be
        # screened on log10 scale so normal wealthy tails are not falsely flagged.
        use_log = False
        screen_vals = vals
        if np.all(vals > 0.0) and float(np.max(vals)) / float(np.min(vals)) >= 100.0:
            raw_skew = float(pd.Series(vals).skew())
            if np.isfinite(raw_skew) and raw_skew > 1.0:
                screen_vals = np.log10(vals)
                use_log = True

        q1, q3 = float(np.percentile(screen_vals, 25)), float(np.percentile(screen_vals, 75))
        iqr = q3 - q1
        lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        tukey_mask = (screen_vals < lo_f) | (screen_vals > hi_f)

        mz, mad = robust_modified_z(screen_vals)
        mz_mask = np.abs(mz) > 3.5 if mad > 0.0 else np.zeros(len(valid), dtype=bool)
        if mad > 0.0:
            active_flag = mz_mask
        elif iqr > 0.0:
            active_flag = tukey_mask
        else:
            # >75% constant (e.g., zero-inflated salaried earnings): fences [0, 0] are uninformative
            active_flag = np.zeros(len(valid), dtype=bool)
            notes.append(
                f"[{col}] Skipped outlier flagging: MAD=0 and IQR=0 "
                "(over 75% of values are identical, e.g., zero-inflated field)."
            )

        rate = float(np.mean(active_flag))
        outlier_rates.append(rate)
        flagged_indices.extend(list(valid.index[active_flag]))

        rows.append(
            {
                "column": col,
                "n_valid": int(len(valid)),
                "scale": "log10" if use_log else "raw",
                "median": round(float(np.median(vals)), 2),
                "iqr_raw": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 2),
                "mad_screen": round(mad, 3),
                "tukey_outliers": int(tukey_mask.sum()),
                "modified_z_outliers": int(mz_mask.sum()),
                "robust_outlier_pct": round(100.0 * rate, 2),
            }
        )

    if not rows:
        return CheckResult(
            name="numeric_outliers",
            category="High-Frequency Checks",
            status="SKIPPED",
            score=None,
            summary="No numeric columns had >= 10 finite observations for outlier screening.",
        )

    mean_rate = float(np.mean(outlier_rates))
    unique_flagged = list(dict.fromkeys(flagged_indices))
    if mean_rate >= 0.08:
        status = "WARNING"
    else:
        status = "PASS"

    score = round(max(40.0, 100.0 - mean_rate * 400.0), 2)
    summary = (
        f"Screened {len(rows)} numeric column(s): mean robust outlier rate is "
        f"{100.0 * mean_rate:.1f}% ({len(unique_flagged)} unique row(s) flagged for review)."
    )

    return CheckResult(
        name="numeric_outliers",
        category="High-Frequency Checks",
        status=status,
        score=score,
        summary=summary,
        metrics={
            "n_columns_screened": len(rows),
            "mean_robust_outlier_pct": round(100.0 * mean_rate, 2),
            "n_flagged_rows": len(unique_flagged),
        },
        tables={"numeric_outliers": rows},
        flagged_indices=unique_flagged,
        notes=notes,
    )


def audit_hfc(df: pd.DataFrame, config: SurveyConfig) -> list[CheckResult]:
    """Run the full High-Frequency Check suite from a SurveyConfig."""
    excl = {
        c
        for c in (
            config.id_col,
            config.enumerator_col,
            config.duration_col,
            config.start_time_col,
            config.end_time_col,
            config.weight_col,
        )
        if c is not None
    }
    return [
        audit_duplicates(df, id_col=config.id_col, exclude_from_fingerprint=excl),
        audit_duration(
            df,
            duration_col=config.duration_col,
            start_time_col=config.start_time_col,
            end_time_col=config.end_time_col,
            min_duration_minutes=config.min_duration_minutes,
        ),
        audit_straightlining(df, battery_cols=config.battery_cols),
        audit_logic_rules(df, rules=config.rules),
        audit_numeric_outliers(
            df,
            numeric_cols=config.numeric_audit_cols,
            sentinels=config.sentinels,
        ),
    ]
