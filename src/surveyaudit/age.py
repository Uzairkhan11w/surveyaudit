"""Demographic age-heaping diagnostics: Whipple's Index and Myers' Blended Index.

Why age heaping matters in surveys:
    When respondents guess their age (or field interviewers round lazily),
    reported ages pile up on terminal digits 0 and 5 (e.g., 30, 35, 40, 45).
    That distorts age brackets, dependency ratios, and cohort analyses.

References:
    - United Nations (1955), Manuals on Methods of Estimating Population, Manual II.
    - Shryock, H. S., & Siegel, J. S. (1976), The Methods and Materials of Demography.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from surveyaudit.results import CheckResult


def whipple_quality_label(index: float) -> str:
    """Return the UN quality classification for Whipple's Index, including 0/5 avoidance.

    Standard UN tiers cover >= 100 (preference for 0/5). Values well below 100
    indicate avoidance of 0/5 (e.g., heaping on even digits).
    """
    if index < 95.0:
        return "Avoidance of 0/5 (Atypical)"
    if index < 105.0:
        return "Highly Accurate"
    if index < 110.0:
        return "Fairly Accurate"
    if index < 125.0:
        return "Approximate"
    if index < 175.0:
        return "Rough"
    return "Very Rough"


def _parse_clean_ages(
    series: pd.Series,
    min_valid_age: int = 0,
    max_valid_age: int = 120,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert an age column into integer ages while tracking data-quality issues.

    Important pandas note:
    An integer column containing NaN becomes float64 (e.g., 25.0, 30.0, NaN).
    We check whether values have nonzero fractional parts (e.g., 34.5) rather
    than simply checking column dtype.
    """
    raw = pd.to_numeric(series, errors="coerce")
    non_null_raw = series.notna()
    unparseable_mask = non_null_raw & raw.isna()

    finite_vals = raw.dropna().to_numpy(dtype=float)
    fractional_mask_series = raw.notna() & (np.abs(raw - np.round(raw)) > 1e-9)
    invalid_range_mask = raw.notna() & ((raw < min_valid_age) | (raw > max_valid_age))
    invalid_mask = unparseable_mask | invalid_range_mask

    clean_series = raw.loc[~invalid_mask & raw.notna()].round().astype(int)
    meta: dict[str, Any] = {
        "total_rows": int(len(series)),
        "missing_count": int((~non_null_raw).sum()),
        "unparseable_count": int(unparseable_mask.sum()),
        "fractional_count": int(fractional_mask_series.sum()),
        "invalid_range_count": int(invalid_range_mask.sum()),
        "clean_count": int(len(clean_series)),
        "n_raw_finite": int(finite_vals.size),
        "flagged_indices": list(series.index[invalid_mask]),
    }
    return clean_series.to_numpy(dtype=int), meta


def whipple_index(
    ages: np.ndarray | pd.Series,
    age_range: tuple[int, int] = (23, 62),
) -> tuple[float, int]:
    """Compute Whipple's Index for digit preference on 0 and 5.

    Formula (standard band 23–62 inclusive = 40 years, 8 ages ending in 0 or 5):
        W = 5 * sum_{x in [23,62], x % 5 == 0} P_x / sum_{x=23}^{62} P_x * 100

    Interpretation:
        100 = no heaping on 0 or 5
        500 = every person reported an age ending in 0 or 5

    Returns:
        (whipple_value, n_in_band)
    """
    lo, hi = age_range
    if lo < 0 or hi <= lo or (hi - lo + 1) % 5 != 0:
        raise ValueError(
            f"age_range={age_range} must be non-negative and have length divisible by 5."
        )

    arr = np.asarray(ages, dtype=float)
    arr = arr[np.isfinite(arr)]
    rounded = np.round(arr).astype(int)
    band = rounded[(rounded >= lo) & (rounded <= hi)]
    n_band = int(band.size)
    if n_band == 0:
        return float("nan"), 0

    n_0_5 = int(np.sum((band % 5) == 0))
    return float(5.0 * n_0_5 / n_band * 100.0), n_band


def myers_blended_index(
    ages: np.ndarray | pd.Series,
    start_age: int = 10,
    n_decades: int = 7,
) -> tuple[float, dict[int, dict[str, float]], int]:
    """Compute Shryock–Siegel Myers' Blended Index across all 10 terminal digits.

    Default (start_age=10, n_decades=7) covers ages 10 to 89 inclusive:
        - S1_d sums ages (start_age + 10*k + d) for k = 0 .. n_decades - 1  (10..79)
        - S2_d sums ages (start_age + 10*k + d) for k = 1 .. n_decades      (20..89)
        - BS_d = (d + 1) * S1_d + (9 - d) * S2_d
        - T_d  = 100 * BS_d / sum_j BS_j
        - Myers = 0.5 * sum_{d=0}^{9} |T_d - 10|

    Algebraic invariant:
        On ANY strictly linear population P_x = A - B*x, every digit shares the
        exact same weighted mean age (49.0 for 10..89), giving Myers == 0.0 exactly.

    Scale:
        0  = no digit preference at all
        90 = all ages heaped on a single terminal digit

    Returns:
        (myers_value, per_digit_table, n_unique_in_span)
    """
    if start_age < 0 or n_decades < 1:
        raise ValueError("start_age must be >= 0 and n_decades >= 1.")

    arr = np.asarray(ages, dtype=float)
    arr = arr[np.isfinite(arr)]
    rounded = np.round(arr).astype(int)

    upper_span = start_age + 10 * (n_decades + 1) - 1  # 89 for (10, 7)
    in_span = rounded[(rounded >= start_age) & (rounded <= upper_span)]
    n_in_span = int(in_span.size)
    if n_in_span == 0:
        return float("nan"), {}, 0

    counts = np.bincount(in_span, minlength=upper_span + 1)
    blended = np.zeros(10, dtype=float)
    s1_vals = np.zeros(10, dtype=float)
    s2_vals = np.zeros(10, dtype=float)

    for d in range(10):
        idx_s1 = [start_age + 10 * k + d for k in range(n_decades)]
        idx_s2 = [start_age + 10 * k + d for k in range(1, n_decades + 1)]
        s1_vals[d] = float(counts[idx_s1].sum())
        s2_vals[d] = float(counts[idx_s2].sum())
        blended[d] = (d + 1) * s1_vals[d] + (9 - d) * s2_vals[d]

    total_blended = float(blended.sum())
    if total_blended <= 0.0:
        return float("nan"), {}, n_in_span

    pct = (blended / total_blended) * 100.0
    myers = float(0.5 * np.sum(np.abs(pct - 10.0)))

    digit_table: dict[int, dict[str, float]] = {}
    for d in range(10):
        digit_table[d] = {
            "digit": d,
            "blended_sum": round(float(blended[d]), 2),
            "percent": round(float(pct[d]), 2),
            "deviation_from_10": round(float(pct[d] - 10.0), 2),
        }
    return myers, digit_table, n_in_span


def _age_score(whipple: float | None, myers: float | None) -> float:
    """Convert Whipple & Myers indices into an interpretable 0–100 quality score."""
    parts: list[float] = []
    if whipple is not None and np.isfinite(whipple):
        # 100 -> 100 pts; penalize both 0/5 preference (>100) and avoidance (<100) symmetrically.
        deviation = abs(whipple - 100.0)
        parts.append(max(0.0, 100.0 - deviation * (100.0 / 75.0)))
    if myers is not None and np.isfinite(myers):
        # 0 -> 100 pts, 10 -> 75, 20 -> 50, 40+ -> 0
        parts.append(max(0.0, 100.0 - myers * 2.5))
    if not parts:
        return 0.0
    return round(float(np.mean(parts)), 2)


def audit_age(
    df: pd.DataFrame,
    age_col: str,
    whipple_age_range: tuple[int, int] = (23, 62),
    myers_start_age: int = 10,
    myers_decades: int = 7,
    min_age_sample: int = 100,
) -> CheckResult:
    """Run full demographic age-quality diagnostics on a survey DataFrame."""
    if age_col not in df.columns:
        return CheckResult(
            name="age_heaping",
            category="Demographic Quality",
            status="SKIPPED",
            score=None,
            summary=f"Age column '{age_col}' was not found in the dataset.",
        )

    clean_ages, meta = _parse_clean_ages(df[age_col])
    notes: list[str] = []

    if meta["unparseable_count"] > 0:
        notes.append(
            f"{meta['unparseable_count']} non-numeric age entries could not be parsed "
            "(e.g., text or binned strings) and were flagged."
        )
    if meta["invalid_range_count"] > 0:
        notes.append(
            f"{meta['invalid_range_count']} ages fell outside [0, 120] and were excluded "
            "from Whipple/Myers indices and flagged for review."
        )
    if meta["fractional_count"] > 0:
        notes.append(
            f"{meta['fractional_count']} non-integer ages (e.g., 34.5) were rounded to the "
            "nearest integer for digit-preference indices."
        )

    w_val, w_n = whipple_index(clean_ages, age_range=whipple_age_range)
    m_val, m_table, m_n = myers_blended_index(
        clean_ages, start_age=myers_start_age, n_decades=myers_decades
    )

    if w_n == 0 and m_n == 0:
        return CheckResult(
            name="age_heaping",
            category="Demographic Quality",
            status="SKIPPED",
            score=None,
            summary="No valid integer ages fell inside the standard Whipple/Myers age bands.",
            metrics=meta,
            flagged_indices=meta["flagged_indices"],
            notes=notes,
        )

    w_finite = np.isfinite(w_val)
    m_finite = np.isfinite(m_val)
    w_label = whipple_quality_label(w_val) if w_finite else "Insufficient Data"

    if w_n < min_age_sample:
        notes.append(
            f"Small Whipple band sample (n={w_n} < {min_age_sample}); interpret index cautiously."
        )
    if m_n < min_age_sample:
        notes.append(
            f"Small Myers span sample (n={m_n} < {min_age_sample}); interpret index cautiously."
        )

    notes.append(
        "Myers' Blended Index is reported on the standard 0–90 half-sum scale "
        "(0 = no preference, 90 = all ages on one digit); Whipple checks only digits 0 and 5."
    )

    # Determine status from UN Whipple tiers (including 0/5 avoidance) + Myers magnitude
    if (w_finite and (w_val >= 125.0 or w_val < 80.0)) or (m_finite and m_val >= 20.0):
        status = "FAIL"
    elif (
        (w_finite and (w_val >= 110.0 or w_val < 95.0))
        or (m_finite and m_val >= 10.0)
        or meta["invalid_range_count"] > 0
        or meta["unparseable_count"] > 0
    ):
        status = "WARNING"
    else:
        status = "PASS"

    score = _age_score(w_val if w_finite else None, m_val if m_finite else None)
    myers_upper = myers_start_age + 10 * (myers_decades + 1) - 1

    top_digit = None
    if m_table:
        top_entry = max(m_table.values(), key=lambda r: r["deviation_from_10"])
        top_digit = int(top_entry["digit"])

    w_text = f"{w_val:.1f} ({w_label})" if w_finite else "N/A"
    m_text = f"{m_val:.1f}/90" if m_finite else "N/A"
    summary = (
        f"Whipple's Index is {w_text} and Myers' Blended Index is {m_text}"
        + (f", with heaviest preference on digit {top_digit}." if top_digit is not None else ".")
    )

    metrics: dict[str, Any] = {
        "whipple_index": round(w_val, 2) if w_finite else None,
        "whipple_un_rating": w_label,
        "whipple_band": f"{whipple_age_range[0]}-{whipple_age_range[1]}",
        "whipple_n": w_n,
        "myers_index": round(m_val, 2) if m_finite else None,
        "myers_scale": "0-90",
        "myers_span": f"{myers_start_age}-{myers_upper}",
        "myers_n": m_n,
        "top_heaped_digit": top_digit,
        "missing_ages": meta["missing_count"],
        "invalid_range_ages": meta["invalid_range_count"],
        "unparseable_ages": meta["unparseable_count"],
        "fractional_ages": meta["fractional_count"],
    }

    tables: dict[str, list[dict[str, Any]]] = {}
    if m_table:
        tables["myers_digit_profile"] = [m_table[d] for d in range(10)]

    return CheckResult(
        name="age_heaping",
        category="Demographic Quality",
        status=status,
        score=score,
        summary=summary,
        metrics=metrics,
        tables=tables,
        flagged_indices=meta["flagged_indices"],
        notes=notes,
    )
