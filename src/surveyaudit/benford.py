"""Guardrailed Benford's Law first-digit test for naturally varying survey amounts.

Statistical design principles:
    1. NEVER run Benford's Law blindly on bounded, ordinal, or assigned fields
       (e.g., age, Likert 1–5 scales, IDs, fixed stipends). Gate every column
       with explicit suitability checks and return SKIPPED_UNSUITABLE if it fails.
    2. Extract the first significant digit using exact Decimal normalization so
       powers of 10 (e.g., 1000.0) never hit IEEE 754 log10 rounding bugs.
    3. Report Nigrini's MAD for size of deviation, but never on its own. MAD is NOT
       sample-size-stable: a perfect Benford sample of n = 100 averages MAD = 0.023,
       above the 0.015 "non-conformity" cutoff. Every MAD is therefore compared with
       what pure chance produces at the same n.
    4. A Benford deviation can ask for a review (WARNING) but never fails a survey.
       Honest data break the law too: household spending in India's PLFS 2024 does.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from surveyaudit.results import CheckResult
from surveyaudit.stats_utils import count_of

# Expected Benford probabilities for leading digits 1..9: log10(1 + 1/d)
BENFORD_PROBS: np.ndarray = np.array([math.log10(1.0 + 1.0 / d) for d in range(1, 10)], dtype=float)

# Column-name patterns that strongly suggest assigned/bounded/identifier variables
_UNSUITABLE_NAME_PATTERN = re.compile(
    r"(^|_)(id|uid|uuid|age|yr|year|month|day|week|dob|gender|sex|likert|rating|"
    r"rank|code|zip|pin|pincode|phone|mobile|ssn|index|idx|flag|is_|has_|binary|round)(_|$)",
    re.IGNORECASE,
)


def first_significant_digit(value: float | int | str | Decimal) -> int | None:
    """Extract the exact first non-zero base-10 digit (1–9) using Decimal arithmetic.

    Examples:
        1000.0  -> 1  (immune to float log10(1000) == 2.9999999999999996!)
        0.0045  -> 4
        -270.3  -> 2  (uses magnitude; caller decides whether to exclude negatives)
        0, NaN  -> None
    """
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not dec.is_finite() or dec == 0:
        return None

    dec_abs = abs(dec).normalize()
    digits = dec_abs.as_tuple().digits
    for digit in digits:
        if digit != 0:
            return int(digit)
    return None


def nigrini_conformity(mad: float) -> str:
    """Classify first-digit Mean Absolute Deviation (MAD) via Nigrini's thresholds."""
    if mad <= 0.006:
        return "Close Conformity"
    if mad <= 0.012:
        return "Acceptable Conformity"
    if mad <= 0.015:
        return "Marginally Acceptable Conformity"
    return "Non-Conformity"


@lru_cache(maxsize=64)
def _null_mads(n: int, n_sims: int = 4000) -> np.ndarray:
    """MAD values that sampling noise alone produces for n perfectly Benford amounts."""
    draws = np.random.default_rng(20240601).multinomial(n, BENFORD_PROBS, size=n_sims)
    return np.sort(np.mean(np.abs(draws / n - BENFORD_PROBS), axis=1))


def mad_pvalue(mad: float, n: int) -> tuple[float, float]:
    """Return (Monte Carlo p-value, MAD expected from chance alone) at sample size n."""
    null = _null_mads(int(n))
    exceed = null.size - int(np.searchsorted(null, mad, side="left"))
    return (exceed + 1) / (null.size + 1), float(null.mean())


def benford_suitability(
    series: pd.Series,
    col_name: str,
    min_n: int = 100,
    min_log10_span: float = 2.0,
    min_distinct: int = 20,
    max_top_value_share: float = 0.25,
    min_log10_sd: float = 0.45,
) -> dict[str, Any]:
    """Check whether a column meets statistical preconditions for Benford's Law."""
    raw = pd.to_numeric(series, errors="coerce")
    total_rows = int(len(series))
    missing_count = int(raw.isna().sum())
    finite = raw.dropna()
    finite = finite[np.isfinite(finite.to_numpy(dtype=float))]
    n_finite = int(len(finite))

    zero_count = int((finite == 0).sum())
    negative_count = int((finite < 0).sum())
    pos = finite[finite > 0]
    n_pos = int(len(pos))

    reasons: list[str] = []
    warnings: list[str] = []

    if n_finite == 0 or n_pos == 0:
        reasons.append("Column contains no strictly positive numeric values.")
        return {
            "suitable": False,
            "reasons": reasons,
            "warnings": warnings,
            "n_total": total_rows,
            "n_missing": missing_count,
            "n_zero": zero_count,
            "n_negative": negative_count,
            "n_positive": 0,
            "log10_span": None,
            "log10_sd": None,
            "n_distinct": 0,
            "top_value_share": None,
        }

    pos_share = n_pos / n_finite
    pos_vals = pos.to_numpy(dtype=float)
    min_val = float(np.min(pos_vals))
    max_val = float(np.max(pos_vals))
    log10_span = float(math.log10(max_val) - math.log10(min_val)) if max_val > min_val else 0.0
    n_distinct = int(pos.nunique())
    top_share = float(pos.value_counts().iloc[0] / n_pos)
    # Robust spread of the bulk of the data. For lognormal amounts the leading-digit
    # distortion is about 2*exp(-2*pi^2*sd^2): 34% at sd = 0.3, but only 4% at sd = 0.45.
    q25, q75 = np.percentile(np.log10(pos_vals), [25, 75])
    log10_sd = float((q75 - q25) / 1.349)

    if _UNSUITABLE_NAME_PATTERN.search(col_name):
        reasons.append(
            f"Column name '{col_name}' looks like a bounded, ordinal, date, or ID field "
            "where Benford's Law does not apply."
        )

    if pos_share < 0.80:
        reasons.append(
            f"Only {pos_share:.0%} of non-null values are strictly positive "
            f"({zero_count} zeros, {negative_count} negatives); "
            "Benford requires mostly positive magnitudes."
        )
    elif zero_count > 0 or negative_count > 0:
        warnings.append(
            f"Excluded {zero_count} zeros and {negative_count} negatives before testing."
        )

    if n_pos < min_n:
        reasons.append(f"Too few positive observations (n={n_pos} < {min_n}).")
    elif n_pos < 500:
        warnings.append(
            f"Moderate sample size (n={n_pos} < 500); only large departures can be detected."
        )

    if log10_span < min_log10_span:
        reasons.append(
            f"Range spans only {log10_span:.2f} orders of magnitude "
            f"(minimum required: {min_log10_span:.1f})."
        )
    elif log10_span < 3.0:
        warnings.append(
            f"Range spans {log10_span:.2f} orders of magnitude (3.0+ is ideal for Benford's Law)."
        )

    too_narrow = log10_span >= min_log10_span and log10_sd < min_log10_sd
    if too_narrow:
        reasons.append(
            f"Most values sit within a narrow range (log10 spread {log10_sd:.2f}, needs "
            f"{min_log10_sd:.2f}). Honest amounts this concentrated break Benford's Law too."
        )

    if n_distinct < min_distinct:
        reasons.append(
            f"Only {n_distinct} distinct positive values (minimum required: {min_distinct}); "
            "looks discrete, ordinal, or fixed-tier."
        )

    if top_share > max_top_value_share:
        reasons.append(
            f"Single most common value accounts for {top_share:.0%} of rows "
            f"(cap: {max_top_value_share:.0%}); suggests fixed stipends, caps, or default entries."
        )

    # Catch classic bounded integer scales like 1..100 or 0..100 even with neutral names
    all_int_like = bool(np.all(np.abs(pos_vals - np.round(pos_vals)) < 1e-9))
    if all_int_like and min_val >= 1 and max_val <= 100 and n_distinct <= 100:
        warnings.append(
            "All values are integers in [1, 100] — verify this is not a bounded score, "
            "percentage, or age field before interpreting Benford deviations."
        )

    return {
        "suitable": len(reasons) == 0,
        "reasons": reasons,
        "warnings": warnings,
        "n_total": total_rows,
        "n_missing": missing_count,
        "n_zero": zero_count,
        "n_negative": negative_count,
        "n_positive": n_pos,
        "log10_span": round(log10_span, 2),
        "log10_sd": round(log10_sd, 2),
        "n_distinct": n_distinct,
        "top_value_share": round(top_share, 4),
    }


def benford_test(series: pd.Series) -> dict[str, Any]:
    """Run first-digit Benford conformity test (MAD, chi-square, per-digit z-scores)."""
    raw = pd.to_numeric(series, errors="coerce")
    pos = raw.dropna()
    pos = pos[np.isfinite(pos.to_numpy(dtype=float)) & (pos > 0)]

    counts = np.zeros(9, dtype=int)
    # Repeated amounts share a digit, so extract once per distinct value.
    for val, cnt in pos.astype(float).value_counts().items():
        d = first_significant_digit(float(val))
        if d is not None:
            counts[d - 1] += int(cnt)

    n = int(counts.sum())
    if n == 0:
        raise ValueError("No valid positive values available for Benford test.")

    obs_prop = counts / n
    exp_counts = n * BENFORD_PROBS
    mad = float(np.mean(np.abs(obs_prop - BENFORD_PROBS)))
    label = nigrini_conformity(mad)
    mad_p, mad_chance = mad_pvalue(mad, n)

    chi2_stat, chi2_p = chisquare(f_obs=counts, f_exp=exp_counts)
    se = np.sqrt(BENFORD_PROBS * (1.0 - BENFORD_PROBS) / n)
    z_scores = (obs_prop - BENFORD_PROBS) / se

    digit_rows: list[dict[str, Any]] = []
    for i in range(9):
        digit_rows.append(
            {
                "digit": i + 1,
                "count": int(counts[i]),
                "observed_pct": round(float(obs_prop[i] * 100.0), 2),
                "expected_pct": round(float(BENFORD_PROBS[i] * 100.0), 2),
                "diff_pct": round(float((obs_prop[i] - BENFORD_PROBS[i]) * 100.0), 2),
                "z_score": round(float(z_scores[i]), 2),
            }
        )

    worst_idx = int(np.argmax(z_scores))
    worst_digit = worst_idx + 1

    return {
        "n_tested": n,
        "mad": round(mad, 5),
        "mad_expected_by_chance": round(mad_chance, 5),
        "mad_pvalue": round(mad_p, 5),
        "nigrini_rating": label,
        "chi2_stat": round(float(chi2_stat), 3),
        "chi2_pvalue": float(chi2_p),
        "most_overrepresented_digit": worst_digit,
        "digit_profile": digit_rows,
    }


def audit_benford(
    df: pd.DataFrame,
    benford_cols: list[str],
    min_n: int = 100,
    min_log10_span: float = 2.0,
    force: bool = False,
) -> CheckResult:
    """Audit specified columns with Benford's Law guarded by suitability checks."""
    if not benford_cols:
        return CheckResult(
            name="benford_digit_test",
            category="Fabrication & Digit Checks",
            status="SKIPPED",
            score=None,
            summary="No money amounts were chosen.",
        )

    col_summary_rows: list[dict[str, Any]] = []
    tables: dict[str, list[dict[str, Any]]] = {}
    notes: list[str] = [
        "Benford's Law is an aggregate screening signal — NOT proof of fraud. "
        "Legitimate price thresholds, tax brackets, or subsidies can shift leading digits."
    ]
    tested_mads: list[float] = []
    excess_mads: list[float] = []
    tested_statuses: list[str] = []
    skipped_cols = 0

    for col in benford_cols:
        if col not in df.columns:
            col_summary_rows.append(
                {
                    "column": col,
                    "status": "SKIPPED",
                    "mad": None,
                    "nigrini_rating": "Column Missing",
                    "chi2_pvalue": None,
                    "n_positive": 0,
                    "log10_span": None,
                    "detail": f"Column '{col}' not found.",
                }
            )
            skipped_cols += 1
            continue

        suit = benford_suitability(
            df[col], col_name=col, min_n=min_n, min_log10_span=min_log10_span
        )
        for w in suit["warnings"]:
            notes.append(f"[{col}] {w}")

        if not suit["suitable"] and not force:
            skipped_cols += 1
            reason_str = " ".join(suit["reasons"])
            notes.append(f"[{col}] Skipped (unsuitable for Benford): {reason_str}")
            col_summary_rows.append(
                {
                    "column": col,
                    "status": "SKIPPED_UNSUITABLE",
                    "mad": None,
                    "nigrini_rating": "Unsuitable",
                    "chi2_pvalue": None,
                    "n_positive": suit["n_positive"],
                    "log10_span": suit["log10_span"],
                    "detail": reason_str,
                }
            )
            continue

        if not suit["suitable"] and force:
            notes.append(
                f"[{col}] Guardrail bypassed with force=True; interpret results cautiously."
            )

        res = benford_test(df[col])
        mad = res["mad"]
        tested_mads.append(mad)
        excess_mads.append(max(0.0, mad - res["mad_expected_by_chance"]))
        if res["n_tested"] > 1000:
            notes.append(
                f"[{col}] Large sample (n={res['n_tested']}): chi-square over-rejects minor "
                "deviations — prioritize Nigrini's MAD."
            )

        # A flag needs both size (Nigrini's cutoff) and evidence (beyond chance at this n).
        beyond_chance = res["mad_pvalue"] < 0.01
        if mad > 0.015 and beyond_chance:
            col_status = "WARNING"
            notes.append(
                f"[{col}] Departs from Benford's Law (MAD={mad:.4f}; chance alone gives about "
                f"{res['mad_expected_by_chance']:.4f} at this n). Leading digit "
                f"{res['most_overrepresented_digit']} is the most over-represented."
            )
        else:
            col_status = "PASS"
            if mad > 0.015:
                notes.append(
                    f"[{col}] MAD={mad:.4f} is above Nigrini's 0.015 cutoff, but that is within "
                    f"what chance produces at n={res['n_tested']}, so it is not flagged."
                )

        tested_statuses.append(col_status)
        tables[f"benford_{col}"] = res["digit_profile"]
        col_summary_rows.append(
            {
                "column": col,
                "status": col_status,
                "mad": mad,
                "mad_expected_by_chance": res["mad_expected_by_chance"],
                "mad_pvalue": res["mad_pvalue"],
                "nigrini_rating": res["nigrini_rating"],
                "chi2_pvalue": round(res["chi2_pvalue"], 5),
                "n_positive": res["n_tested"],
                "log10_span": suit["log10_span"],
                "detail": f"Most over-represented digit: {res['most_overrepresented_digit']}",
            }
        )

    tables["benford_columns"] = col_summary_rows

    if not tested_statuses:
        return CheckResult(
            name="benford_digit_test",
            category="Fabrication & Digit Checks",
            status="SKIPPED_UNSUITABLE",
            score=None,
            summary=(
                f"Benford's Law does not apply to {count_of(len(benford_cols), 'column')} "
                "chosen, so nothing was tested."
            ),
            metrics={"n_requested": len(benford_cols), "n_tested": 0, "n_skipped": skipped_cols},
            tables=tables,
            notes=notes,
        )

    if "WARNING" in tested_statuses:
        overall_status = "WARNING"
    else:
        overall_status = "PASS"

    # Score only the part of MAD that chance does not explain: 0 -> 100, 0.030+ -> 0
    col_scores = [max(0.0, 100.0 - m * 3300.0) for m in excess_mads]
    overall_score = round(float(np.mean(col_scores)), 2)

    n_fail = sum(1 for s in tested_statuses if s == "WARNING")
    n_tested = len(tested_statuses)
    if n_fail:
        summary = (
            f"First digits in {n_fail} of {count_of(n_tested, 'column')} depart from "
            "Benford's Law by more than chance explains."
        )
    else:
        summary = f"First digits follow Benford's Law in {count_of(n_tested, 'column')} tested."
    if skipped_cols:
        summary += f" {count_of(skipped_cols, 'column')} left out as unsuitable."

    return CheckResult(
        name="benford_digit_test",
        category="Fabrication & Digit Checks",
        status=overall_status,
        score=overall_score,
        summary=summary,
        metrics={
            "n_requested": len(benford_cols),
            "n_tested": len(tested_statuses),
            "n_skipped": skipped_cols,
            "n_nonconforming": n_fail,
            "mean_mad": round(float(np.mean(tested_mads)), 5),
        },
        tables=tables,
        notes=notes,
    )
