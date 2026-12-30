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
from surveyaudit.stats_utils import count_of, ratio_with_cluster_se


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


def whipple_interval(
    ages: np.ndarray | pd.Series,
    age_range: tuple[int, int] = (23, 62),
    weights: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
) -> dict[str, float]:
    """Whipple's Index with a standard error, optionally weighted and cluster-robust.

    The index is 500 times the share of band ages ending in 0 or 5, so its standard
    error is that of an ordinary survey ratio (see `ratio_with_cluster_se`).
    """
    a = np.asarray(ages, dtype=float)
    ok = np.isfinite(a)
    r = np.where(ok, np.round(np.where(ok, a, 0.0)), -1.0)
    band = (r >= age_range[0]) & (r <= age_range[1])
    share, se = ratio_with_cluster_se(band & (r % 5 == 0), band, weights, clusters)
    return {
        "index": 500.0 * share,
        "se": 500.0 * se,
        "low": 500.0 * (share - 1.96 * se),
        "high": 500.0 * (share + 1.96 * se),
        "z": (share - 0.2) / se if se and np.isfinite(se) and se > 0 else float("nan"),
    }


def myers_noise(
    ages: np.ndarray | pd.Series,
    observed: float,
    start_age: int = 10,
    n_decades: int = 7,
    n_effective: float | None = None,
    n_sims: int = 1000,
) -> tuple[float, float]:
    """Return (p-value, Myers' index expected from chance alone) at this sample size.

    Myers' index cannot be negative, so a small honest survey still scores above
    zero (about 13 at n = 100). The no-heaping population is the observed age
    distribution smoothed over ten years, which removes any digit preference.
    """
    arr = np.asarray(ages, dtype=float)
    r = np.round(arr[np.isfinite(arr)]).astype(int)
    n_ages = 10 * (n_decades + 1)
    r = r[(r >= start_age) & (r < start_age + n_ages)] - start_age
    n = int(round(n_effective if n_effective else r.size))
    if r.size == 0 or n < 1:
        return float("nan"), float("nan")
    counts = np.bincount(r, minlength=n_ages).astype(float)
    kernel = np.r_[0.5, np.ones(9), 0.5]
    smooth = np.convolve(counts, kernel, "same") / np.convolve(np.ones(n_ages), kernel, "same")
    draws = np.random.default_rng(20240602).multinomial(n, smooth / smooth.sum(), size=n_sims)
    decades = draws.reshape(n_sims, n_decades + 1, 10)
    d = np.arange(10)
    blended = (d + 1) * decades[:, :-1].sum(axis=1) + (9 - d) * decades[:, 1:].sum(axis=1)
    totals = np.maximum(blended.sum(axis=1, keepdims=True), 1)
    null = 0.5 * np.abs(100.0 * blended / totals - 10.0).sum(axis=1)
    # A smooth population is not perfectly linear, so centre on what the smooth curve gives.
    return float((np.sum(null >= observed - 1e-9) + 1) / (n_sims + 1)), float(null.mean())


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
    weight_col: str | None = None,
    psu_col: str | None = None,
) -> CheckResult:
    """Run full demographic age-quality diagnostics on a survey DataFrame.

    An alarm needs size (the UN cutoffs) and evidence (more than sampling noise).
    The headline index is unweighted because it judges the interviews themselves; a
    weighted version is added when a weight column is known, and standard errors
    respect PSU clustering when a PSU column is known.
    """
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
            summary="Nobody in this file is in the age range the check uses (10 to 89).",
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

    raw_ages = pd.to_numeric(df[age_col], errors="coerce").to_numpy(dtype=float)
    usable = np.isfinite(raw_ages) & (raw_ages >= 0) & (raw_ages <= 120)
    psu = df.loc[usable, psu_col].to_numpy() if psu_col and psu_col in df.columns else None
    w_ci = whipple_interval(raw_ages[usable], whipple_age_range, clusters=psu)
    w_weighted: dict[str, float] | None = None
    if weight_col and weight_col in df.columns:
        wt = pd.to_numeric(df[weight_col], errors="coerce").to_numpy(dtype=float)[usable]
        wt = np.where(np.isfinite(wt) & (wt > 0), wt, 0.0)
        if wt.sum() > 0:
            w_weighted = whipple_interval(raw_ages[usable], whipple_age_range, wt, psu)

    # Clustering shrinks the information in the sample; carry the same factor over to Myers.
    srs_se = 500.0 * np.sqrt(max(w_val / 500.0 * (1 - w_val / 500.0), 0.0) / w_n) if w_n else 0.0
    design = max(1.0, (w_ci["se"] / srs_se) ** 2) if srs_se > 0 and w_ci["se"] > 0 else 1.0
    m_p, m_chance = myers_noise(
        clean_ages, m_val, myers_start_age, myers_decades, n_effective=m_n / design
    )
    # A constant digit pattern has no sampling error at all, so it counts as evidence.
    w_evidence = bool(w_finite and (abs(w_ci["z"]) > 2.576 if w_ci["se"] > 0 else w_val != 100.0))
    m_evidence = bool(m_finite and m_p < 0.01)

    if (w_evidence and (w_val >= 125.0 or w_val < 80.0)) or (m_evidence and m_val >= 20.0):
        status = "FAIL"
    elif (
        (w_evidence and (w_val >= 110.0 or w_val < 90.0))
        or (m_evidence and m_val >= 10.0)
        or meta["invalid_range_count"] > 0
        or meta["unparseable_count"] > 0
    ):
        status = "WARNING"
    else:
        status = "PASS"
    if status == "PASS" and w_finite and (w_val >= 110.0 or w_val < 90.0 or m_val >= 10.0):
        notes.append(
            f"The indices look high, but a sample this small (n={w_n} in the Whipple band) "
            "produces values like these by chance, so nothing is flagged."
        )

    # Score only what sampling noise cannot explain.
    score = _age_score(
        (w_val if w_evidence else 100.0) if w_finite else None,
        (max(0.0, m_val - m_chance) if m_evidence else 0.0) if m_finite else None,
    )
    myers_upper = myers_start_age + 10 * (myers_decades + 1) - 1

    top_digit = None
    if m_table:
        top_entry = max(m_table.values(), key=lambda r: r["deviation_from_10"])
        top_digit = int(top_entry["digit"])

    w_text = f"{w_val:.1f} (UN rating: {w_label})" if w_finite else "not available"
    m_text = f"{m_val:.1f} out of 90" if m_finite else "not available"
    notes.insert(0, f"Whipple's index: {w_text}. Myers' blended index: {m_text}.")
    if w_evidence and w_val >= 110.0:
        summary = (
            f"Ages ending in 0 or 5 are reported {w_val - 100.0:.0f}% more often than they "
            "should be."
        )
    elif w_evidence and w_val < 90.0:
        summary = f"Ages ending in 0 or 5 are {100.0 - w_val:.0f}% rarer than they should be."
    elif m_evidence and m_val >= 10.0:
        summary = f"Ages ending in {top_digit} are reported more often than they should be."
    elif w_finite:
        summary = "Ages ending in 0 or 5 are about as common as they should be."
    else:
        summary = "Too few people aged 23 to 62 to measure rounding to 0 and 5."
    n_bad = meta["invalid_range_count"] + meta["unparseable_count"]
    if n_bad:
        summary += f" {count_of(n_bad, 'age is', 'ages are')} impossible or unreadable."

    metrics: dict[str, Any] = {
        "whipple_index": round(w_val, 2) if w_finite else None,
        "whipple_ci_low": round(w_ci["low"], 1) if np.isfinite(w_ci["se"]) else None,
        "whipple_ci_high": round(w_ci["high"], 1) if np.isfinite(w_ci["se"]) else None,
        "whipple_weighted": round(w_weighted["index"], 2) if w_weighted else None,
        "whipple_un_rating": w_label,
        "whipple_band": f"{whipple_age_range[0]}-{whipple_age_range[1]}",
        "whipple_n": w_n,
        "myers_index": round(m_val, 2) if m_finite else None,
        "myers_expected_by_chance": round(m_chance, 2) if np.isfinite(m_chance) else None,
        "myers_pvalue": round(m_p, 4) if np.isfinite(m_p) else None,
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
    per_age = np.bincount(clean_ages, minlength=100)[:100] if clean_ages.size else np.zeros(100)
    tables["age_counts"] = [{"age": i, "count": int(c)} for i, c in enumerate(per_age)]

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
