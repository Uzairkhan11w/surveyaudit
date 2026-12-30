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
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

from surveyaudit.config import DEFAULT_SENTINELS, LogicRule, SurveyConfig
from surveyaudit.missingness import sentinel_mask
from surveyaudit.results import CheckResult
from surveyaudit.stats_utils import count_of, robust_modified_z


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


def _agreeing_pairs(codes: np.ndarray) -> float:
    counts = np.unique(codes, return_counts=True)[1].astype(float)
    return float(np.sum(counts * (counts - 1.0))) / 2.0


def _information_overlap(columns: list[np.ndarray], max_rows: int = 5_000) -> float:
    """Share of the columns' information that is not a repeat of another column (0 to 1).

    Matching on age and then on parent's age is not two independent coincidences. Going
    from the most to the least informative column, each one is credited only with what it
    adds to the earlier column that predicts it best. Information is Renyi entropy of
    order 2: -log2 of the chance that two people agree.
    """
    if len(columns) < 2:
        return 1.0
    if len(columns[0]) > max_rows:
        pick = np.random.default_rng(0).choice(len(columns[0]), max_rows, replace=False)
        columns = [c[pick] for c in columns]
    n_pairs = len(columns[0]) * (len(columns[0]) - 1) / 2.0
    ranked = sorted(((_agreeing_pairs(c), i) for i, c in enumerate(columns)))
    alone = added = 0.0
    for k, (agree, i) in enumerate(ranked):
        share = (agree + 1.0) / (n_pairs + 1.0)
        worst = share
        width = int(columns[i].max()) + 2
        for other_agree, j in ranked[:k][-40:]:
            both = _agreeing_pairs(columns[j].astype(np.int64) * width + columns[i])
            expected = other_agree * share
            # Discount only on evidence: clearly more joint agreement than independence gives.
            if both > expected + 3.0 * np.sqrt(expected) + 3.0:
                worst = max(worst, both / other_agree)
        alone -= np.log2(share)
        added -= np.log2(worst)
    return added / alone if alone > 0.0 else 1.0


def exact_copy_mask(df: pd.DataFrame, exclude_cols: set[str]) -> tuple[pd.Series, pd.Series]:
    """Mark rows identical to another row, unless answers that common would match by chance.

    In a short questionnaire many honest people answer identically. A match counts only when
    (number of pairs) * P(two people give exactly these answers) < 0.01, the same rule the
    near-copy search uses. Returns (copies, all matching rows).
    """
    dup = duplicate_fingerprint_mask(df, exclude_cols)
    if not dup.any():
        return dup, dup
    canon = _canonicalize_for_fingerprint(df[[c for c in df.columns if c not in exclude_cols]])
    n, at = len(df), np.flatnonzero(dup.to_numpy())
    coded, bits = [], np.zeros(len(at))
    for c in canon.columns:
        codes, values = pd.factorize(canon[c], use_na_sentinel=False)
        if len(values) < 2:
            continue
        coded.append(codes)
        bits -= np.log2(np.bincount(codes)[codes[at]] / n)
    bits = bits * _information_overlap(coded)
    unlikely = np.log2(n * (n - 1) / 2.0) - bits < np.log2(0.01)
    out = np.zeros(n, dtype=bool)
    out[at[unlikely]] = True
    return pd.Series(out, index=df.index), dup


def near_duplicate_pairs(
    df: pd.DataFrame,
    exclude_cols: set[str],
    min_share: float = 0.85,
    block_col: str | None = None,
    household_col: str | None = None,
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS,
    max_rows: int = 4000,
    min_columns: int = 10,
) -> tuple[list[dict[str, Any]], str | None]:
    """Find interviews that agree on almost every answer but not all of them.

    Someone who fabricates by copying usually edits an answer or two, which defeats
    exact matching. Kuriakose & Robbins (2016) flag pairs agreeing on 85% of answers;
    Simmons et al. (Pew, 2016) showed that rule also flags honest surveys where most
    people answer alike. So agreement is weighed as in record linkage (Fellegi & Sunter,
    1969): matching on a rare answer is strong evidence, matching on a common one is not.

        information of a match on question c = -log2(sum_k p_ck^2), less what other
        questions already imply
        a pair is reported when share >= min_share AND
        (number of pairs compared) * 2^(-information) < 0.01

    Returns (pairs, reason_skipped).
    """
    if len(df) > max_rows and not (block_col and block_col in df.columns):
        return [], f"files over {max_rows:,} rows are compared within interviewer; none was given"
    cols = [c for c in df.columns if c not in exclude_cols]
    coded, info, kept = [], [], []
    for c in cols:
        s = _canonicalize_for_fingerprint(df[[c]])[c].mask(sentinel_mask(df[c], sentinels))
        codes, uniques = pd.factorize(s)
        if len(uniques) < 2:
            continue
        freq = np.bincount(codes[codes >= 0]).astype(float)
        coded.append(codes.astype(np.int32))
        info.append(-np.log2(np.sum((freq / freq.sum()) ** 2)))
        kept.append(c)
    if len(kept) < min_columns:
        return [], f"needs at least {min_columns} answer columns that vary (found {len(kept)})"
    mat = np.column_stack(coded)
    bits = np.array(info) * _information_overlap([c + 1 for c in coded])

    n = len(df)
    if n <= max_rows:
        blocks = [np.arange(n)]
    else:
        groups = pd.Series(np.arange(n)).groupby(df[block_col].to_numpy())
        blocks = [g.to_numpy() for _, g in groups if 2 <= len(g) <= max_rows]

    n_compared = max(1.0, sum(len(b) * (len(b) - 1) / 2 for b in blocks))
    hh = df[household_col].to_numpy() if household_col and household_col in df.columns else None
    pairs: list[dict[str, Any]] = []
    for block in blocks:
        m = mat[block]
        for start in range(0, len(block), 200):
            left = m[start : start + 200, None, :]
            both = (left >= 0) & (m[None, :, :] >= 0)
            same = both & (left == m[None, :, :])
            n_both, n_same = both.sum(axis=2), same.sum(axis=2)
            hit = (n_same >= min_share * n_both) & (n_same < n_both) & (n_both >= min_columns)
            for i, j in zip(*np.nonzero(hit)):
                a, b = block[start + i], block[j]
                if a >= b or (hh is not None and hh[a] == hh[b]):
                    continue
                strength = float(same[i, j] @ bits)
                if n_compared * 2.0**-strength >= 0.01:
                    continue
                differs = [kept[k] for k in np.nonzero(both[i, j] & ~same[i, j])[0]]
                pairs.append(
                    {
                        "row_a": df.index[a],
                        "row_b": df.index[b],
                        "answers_compared": int(n_both[i, j]),
                        "match_pct": round(100.0 * n_same[i, j] / n_both[i, j], 1),
                        "differs_on": ", ".join(differs),
                    }
                )
    return pairs, None


def audit_duplicates(
    df: pd.DataFrame,
    id_col: str | None = None,
    exclude_from_fingerprint: set[str] | None = None,
    household_col: str | None = None,
    geography_cols: set[str] | None = None,
    enumerator_col: str | None = None,
    near_duplicate_share: float = 0.85,
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS,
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
    has_hh = bool(household_col and household_col in df.columns)
    if has_hh:
        excl.add(household_col)
    dup_fp_mask, matches = exact_copy_mask(df, exclude_cols=excl)
    n_same_household = 0
    if has_hh and matches.any():
        # Twins and similar siblings share every household answer; only a match that
        # reaches a different household is suspicious.
        canon = _canonicalize_for_fingerprint(
            df.loc[matches, [c for c in df.columns if c not in excl]]
        )
        key = hash_pandas_object(canon, index=False)
        spans = df.loc[matches, household_col].groupby(key.to_numpy()).transform("nunique") > 1
        n_same_household = int((~spans).sum())
        matches = matches & spans.reindex(df.index, fill_value=False)
        dup_fp_mask = dup_fp_mask & matches
    n_by_chance = int((matches & ~dup_fp_mask).sum())

    near, near_skipped = near_duplicate_pairs(
        df,
        exclude_cols=excl | set(geography_cols or set()),
        min_share=near_duplicate_share,
        block_col=enumerator_col,
        household_col=household_col,
        sentinels=sentinels,
    )
    near_idx = {p["row_a"] for p in near} | {p["row_b"] for p in near}
    near_mask = pd.Series(df.index.isin(near_idx), index=df.index)

    # Cloned rows have DIFFERENT IDs (or no ID col) yet identical substantive answers
    cloned_mask = dup_fp_mask & ~dup_id_mask
    combined_mask = dup_id_mask | dup_fp_mask | near_mask
    n_near = int((near_mask & ~dup_fp_mask).sum())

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
    if near_skipped:
        notes.append(f"Near-copy comparison was skipped: {near_skipped}.")
    elif near:
        notes.append(
            "Near-copies agree on almost every answer, including rare ones that chance would not "
            "repeat. Check the two paper or audio records before drawing any conclusion."
        )
    if n_by_chance:
        notes.append(
            f"{n_by_chance:,} rows match another row, but on answers so common that chance "
            "explains it, so they are not counted."
        )
    if n_same_household:
        notes.append(
            f"{n_same_household} matching rows were inside a single household "
            "(twins or similar siblings) and are not counted."
        )
    if not combined_mask.any():
        status = "PASS"
    elif dup_rate >= 0.05 or (n_cloned + n_near >= 10 and dup_rate >= 0.01):
        status = "FAIL"
    else:
        status = "WARNING"

    score = round(max(0.0, 100.0 - dup_rate * 500.0), 2)
    found = [
        f"{count_of(n_dup_id, 'row')} with a repeated ID" if n_dup_id else "",
        f"{count_of(n_cloned, 'exact copy', 'exact copies')} under different IDs"
        if n_cloned
        else "",
        f"{count_of(n_near, 'near-copy', 'near-copies')} with an answer or two changed"
        if n_near
        else "",
    ]
    found = [f for f in found if f]
    summary = (
        f"Found {', '.join(found[:-1])}{' and ' if len(found) > 1 else ''}{found[-1]}."
        if found
        else "No repeated IDs, copies or near-copies."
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
            "near_copy_rows": n_near,
            "same_household_matches_ignored": n_same_household,
            "chance_matches_ignored": n_by_chance,
            "duplicate_rate_pct": round(100.0 * dup_rate, 2),
        },
        tables={"near_copy_pairs": near[:200]} if near else {},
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
            summary="No interview length was given.",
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
            summary="Every interview length is zero or negative.",
            metrics={"n_negative_or_zero": int(neg_zero_mask.sum())},
            flagged_indices=list(df.index[neg_zero_mask]),
        )

    med = float(np.median(pos_vals))
    if med > 300.0 and min_duration_minutes is None:
        notes.append(
            f"Median duration is {med:.1f} — confirm units (looks like seconds rather than "
            "minutes)."
        )

    # Interview lengths are right-skewed, so the robust z-score works on the log scale.
    mz, mad = robust_modified_z(np.log(pos_vals))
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
    elif flag_rate >= 0.01:  # a stray long interview in a thousand is normal fieldwork
        status = "WARNING"
    else:
        status = "PASS"

    score = round(
        max(
            0.0,
            100.0
            - (n_neg / n_valid) * 400.0
            - (n_speed / n_valid) * 300.0
            - (n_long / n_valid) * 80.0,
        ),
        2,
    )
    odd = [
        f"{n_speed:,} far shorter" if n_speed else "",
        f"{n_neg:,} zero or negative" if n_neg else "",
        f"{n_long:,} unusually long" if n_long else "",
    ]
    summary = f"A typical interview took {med:.1f} minutes. " + (
        f"Flagged: {', '.join(o for o in odd if o)}." if any(odd) else "None stands out."
    )
    notes.append(f"Times taken from {source_desc}.")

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
            "mad_duration": round(float(np.median(np.abs(pos_vals - med))), 2),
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
    answered = sub.notna().to_numpy()
    answers = sub.astype(object).where(sub.notna(), None).to_numpy(dtype=object)
    first = answers[np.arange(len(sub)), answered.argmax(axis=1)]
    same = ((answers == first[:, None]) | ~answered).all(axis=1)
    return pd.Series((answered.sum(axis=1) >= min_answered) & same, index=df.index)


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
                f"This needs at least {min_answered} rating questions that share a scale; "
                f"{len(present)} chosen."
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
            summary="Nobody answered enough rating questions to judge.",
        )

    mask = straightlining_mask(df, present, min_answered=min_answered)
    n_flag = int(mask.sum())
    rate = float(n_flag / n_eligible)

    # Flag on the lower end of a 95% (Wilson) interval, so a small survey needs a bigger share.
    z = 1.645
    centre = rate + z * z / (2 * n_eligible)
    margin = z * np.sqrt(rate * (1 - rate) / n_eligible + z * z / (4 * n_eligible**2))
    at_least = float((centre - margin) / (1 + z * z / n_eligible))
    if at_least >= 0.15:
        status = "FAIL"
    elif at_least >= 0.05:
        status = "WARNING"
    else:
        status = "PASS"

    score = round(max(0.0, 100.0 - rate * 300.0), 2)
    summary = (
        f"{n_flag:,} of {n_eligible:,} people gave the same answer to all {len(present)} "
        "rating questions."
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
            summary="No rules were given.",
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

        passed, applicable = _eval_predicate(df, rule.column, rule.op, rule.value, rule.compare_col)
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
            summary="The rules name columns that are not in this file.",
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
    n_active = len(rules) - skipped_rules
    if total_violations:
        summary = (
            f"{count_of(len(unique_flagged), 'row breaks', 'rows break')} at least one of "
            f"{count_of(n_active, 'rule')}."
        )
    else:
        summary = f"Every row obeys {'the rule' if n_active == 1 else f'all {n_active} rules'}."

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
        notes=["Rules run via explicit safe operators — Python eval()/exec() is never used."],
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
            summary="No numbers were chosen.",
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
            summary="No chosen column has 10 or more numbers.",
        )

    mean_rate = float(np.mean(outlier_rates))
    unique_flagged = list(dict.fromkeys(flagged_indices))
    if mean_rate >= 0.08:
        status = "WARNING"
    else:
        status = "PASS"

    score = round(max(40.0, 100.0 - mean_rate * 400.0), 2)
    summary = (
        f"{count_of(len(unique_flagged), 'row holds', 'rows hold')} a value far outside the rest "
        f"in {count_of(len(rows), 'column')} checked."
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


def hfc_checks(df: pd.DataFrame, config: SurveyConfig) -> dict[str, Callable[[], CheckResult]]:
    """Return the high-frequency checks by name, ready to run."""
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
    return {
        "duplicates": lambda: audit_duplicates(
            df,
            id_col=config.id_col,
            exclude_from_fingerprint=excl,
            household_col=config.household_col,
            geography_cols={c for c in (config.strata_col, config.psu_col) if c},
            enumerator_col=config.enumerator_col,
            near_duplicate_share=config.near_duplicate_share,
            sentinels=config.sentinels,
        ),
        "interview_duration": lambda: audit_duration(
            df,
            duration_col=config.duration_col,
            start_time_col=config.start_time_col,
            end_time_col=config.end_time_col,
            min_duration_minutes=config.min_duration_minutes,
        ),
        "straightlining": lambda: audit_straightlining(df, battery_cols=config.battery_cols),
        "logic_rules": lambda: audit_logic_rules(df, rules=config.rules),
        "numeric_outliers": lambda: audit_numeric_outliers(
            df,
            numeric_cols=config.numeric_audit_cols,
            sentinels=config.sentinels,
        ),
    }


def audit_hfc(df: pd.DataFrame, config: SurveyConfig) -> list[CheckResult]:
    """Run the full High-Frequency Check suite from a SurveyConfig."""
    return [check() for check in hfc_checks(df, config).values()]
