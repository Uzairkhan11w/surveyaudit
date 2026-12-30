"""Survey weighting health diagnostics: Kish's DEFF, n_eff, Gini, and cluster ICC.

Why weighting health matters:
    Survey sampling weights adjust for unequal selection probabilities and
    non-response. However, if a handful of households carry massive weights,
    they dominate every estimate and inflate variance — shrinking your
    effective sample size far below the raw number of interviews.

References:
    - Kish, L. (1965), Survey Sampling. (Unequal-weighting effect: 1 + CV^2(w)).
    - Donner, A., & Klar, N. (2000), Design and Analysis of Cluster Randomization Trials.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from surveyaudit.config import DEFAULT_SENTINELS
from surveyaudit.missingness import sentinel_mask
from surveyaudit.results import CheckResult


def kish_deff(weights: np.ndarray) -> tuple[float, float]:
    """Compute scale-invariant Kish's unequal-weighting DEFF and n_eff.

    Formula:
        u_i = w_i / mean(w)          (scale-invariant normalization avoids overflow)
        DEFF_w = mean(u_i^2)         (= 1 + CV_pop^2(w))
        n_eff = n / DEFF_w

    Returns:
        (deff_w, n_eff)
    """
    arr = np.asarray(weights, dtype=float)
    pos = arr[np.isfinite(arr) & (arr > 0.0)]
    n = int(pos.size)
    if n == 0:
        return float("nan"), 0.0

    # Overflow-safe scaling: divide by max first if extremely large, then mean.
    # For strictly positive weights, dividing by any positive constant leaves DEFF unchanged.
    scaled_max = pos / float(np.max(pos))
    mean_scaled = float(np.mean(scaled_max))
    if mean_scaled <= 0.0 or not np.isfinite(mean_scaled):
        return float("nan"), 0.0

    u = scaled_max / mean_scaled
    deff = float(np.mean(u * u))
    n_eff = float(n / deff) if deff > 0.0 else 0.0
    return deff, n_eff


def gini_coefficient(values: np.ndarray) -> float:
    """Compute the Gini coefficient of non-negative weights (0 = all equal, ->1 = concentrated)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr) & (arr >= 0.0)]
    n = arr.size
    if n == 0:
        return float("nan")
    max_val = float(np.max(arr))
    if max_val == 0.0:
        return 0.0
    # Divide by max before summing so extreme magnitudes (e.g., 1e308) cannot overflow to inf.
    scaled = arr / max_val
    total = float(np.sum(scaled))
    if total == 0.0:
        return 0.0
    sorted_vals = np.sort(scaled / total)
    idx = np.arange(1, n + 1, dtype=float)
    return float(np.clip(2.0 * np.sum(idx * sorted_vals) / n - (n + 1.0) / n, 0.0, 1.0))


def cluster_icc(
    values: np.ndarray | pd.Series,
    clusters: np.ndarray | pd.Series,
    units: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Estimate one-way ANOVA intraclass correlation ICC(1) for clustered survey data.

    Uses the unbalanced-cluster formula (effective cluster size m_0):
        m_0 = (N - sum(m_j^2) / N) / (k - 1)
        ICC = (MS_between - MS_within) / (MS_between + (m_0 - 1) * MS_within)

    `units` (household IDs) matters on person-level files. A household answer such as
    monthly spending is repeated on every member's row; counting each copy as a new
    observation makes clusters look far more alike than they are. When the value is
    constant inside every unit, one row per unit is kept.

    Returns both raw ICC and clipped [0, 1] ICC used for cluster design effect:
        DEFF_cluster ≈ 1 + (m_0 - 1) * ICC_clipped
    """
    tmp = pd.DataFrame({"y": pd.to_numeric(values, errors="coerce"), "g": clusters})
    collapsed = False
    if units is not None:
        tmp["u"] = np.asarray(units)
        tmp = tmp.dropna()
        if len(tmp) and tmp.groupby("u", observed=True)["y"].nunique().max() == 1:
            n_before = len(tmp)
            tmp = tmp.drop_duplicates("u")
            collapsed = len(tmp) < n_before
    tmp = tmp.dropna()
    if len(tmp) < 4:
        return {"status": "SKIPPED", "reason": "Fewer than 4 valid (value, cluster) pairs."}

    groups = tmp.groupby("g", observed=True)["y"]
    sizes = groups.size().to_numpy(dtype=float)
    k = int(sizes.size)
    n_total = float(len(tmp))
    if k < 2 or n_total <= k:
        return {
            "status": "SKIPPED",
            "reason": "Need at least 2 clusters and more observations than clusters.",
        }

    m0 = float((n_total - np.sum(sizes * sizes) / n_total) / (k - 1))
    if m0 <= 1.0:
        return {"status": "SKIPPED", "reason": "Effective cluster size m_0 <= 1."}

    grand_mean = float(tmp["y"].mean())
    group_means = groups.mean().to_numpy(dtype=float)
    ss_between = float(np.sum(sizes * (group_means - grand_mean) ** 2))
    ss_total = float(np.sum((tmp["y"].to_numpy(dtype=float) - grand_mean) ** 2))
    ss_within = max(0.0, ss_total - ss_between)

    if ss_total == 0.0:
        return {"status": "SKIPPED", "reason": "Outcome column is constant (zero variance)."}

    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_total - k)
    denom = ms_between + (m0 - 1.0) * ms_within
    if denom <= 0.0:
        return {"status": "SKIPPED", "reason": "Zero ANOVA variance denominator."}

    icc_raw = float((ms_between - ms_within) / denom)
    icc_clipped = float(np.clip(icc_raw, 0.0, 1.0))
    deff_cluster = float(1.0 + (m0 - 1.0) * icc_clipped)

    return {
        "status": "OK",
        "n_clusters": k,
        "n_obs": int(n_total),
        "one_row_per_household": collapsed,
        "m0_effective_cluster_size": round(m0, 2),
        "icc_raw": round(icc_raw, 4),
        "icc_clipped": round(icc_clipped, 4),
        "deff_cluster_approx": round(deff_cluster, 3),
    }


def _top_share(weights: np.ndarray, frac: float) -> float:
    """Fraction of total weight mass held by the largest `frac` share of rows."""
    n = weights.size
    if n == 0:
        return float("nan")
    k = max(1, int(np.ceil(n * frac)))
    normed = weights / float(np.max(weights))
    total = float(np.sum(normed))
    top_sum = float(np.sum(np.sort(normed)[-k:]))
    return float(top_sum / total) if total > 0.0 else float("nan")


def _weight_score(deff: float, invalid_share: float) -> float:
    """Map Kish DEFF_w and invalid-weight share into a 0–100 score."""
    if deff <= 1.0:
        base = 100.0
    elif deff <= 2.0:
        base = 100.0 - (deff - 1.0) * 25.0  # 1.0->100, 2.0->75
    elif deff <= 4.0:
        base = 75.0 - (deff - 2.0) * 25.0  # 2.0->75, 4.0->25
    else:
        base = max(0.0, 25.0 - (deff - 4.0) * 10.0)
    penalty = min(60.0, invalid_share * 400.0)
    return round(max(0.0, base - penalty), 2)


def audit_weights(
    df: pd.DataFrame,
    weight_col: str,
    strata_col: str | None = None,
    psu_col: str | None = None,
    outcome_col: str | None = None,
    household_col: str | None = None,
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS,
) -> CheckResult:
    """Run sampling-weight health diagnostics on a survey DataFrame."""
    if weight_col not in df.columns:
        return CheckResult(
            name="survey_weights",
            category="Sampling Weights",
            status="SKIPPED",
            score=None,
            summary=f"Weight column '{weight_col}' was not found in the dataset.",
        )

    raw = pd.to_numeric(df[weight_col], errors="coerce")
    non_null_orig = df[weight_col].notna()
    unparseable_mask = non_null_orig & raw.isna()
    missing_mask = ~non_null_orig
    inf_mask = raw.notna() & ~np.isfinite(raw.to_numpy(dtype=float, na_value=np.nan))
    zero_mask = raw.notna() & np.isfinite(raw) & (raw == 0.0)
    neg_mask = raw.notna() & np.isfinite(raw) & (raw < 0.0)
    invalid_mask = missing_mask | unparseable_mask | inf_mask | zero_mask | neg_mask
    valid_mask = ~invalid_mask

    n_total = int(len(df))
    n_valid = int(valid_mask.sum())
    n_invalid = int(invalid_mask.sum())
    flagged = list(df.index[invalid_mask])

    if n_valid == 0:
        return CheckResult(
            name="survey_weights",
            category="Sampling Weights",
            status="FAIL" if n_total > 0 else "SKIPPED",
            score=0.0 if n_total > 0 else None,
            summary="No strictly positive finite sampling weights were found.",
            metrics={
                "n_total": n_total,
                "n_valid": 0,
                "n_invalid": n_invalid,
                "missing_count": int(missing_mask.sum()),
                "zero_count": int(zero_mask.sum()),
                "negative_count": int(neg_mask.sum()),
                "infinite_count": int(inf_mask.sum()),
                "unparseable_count": int(unparseable_mask.sum()),
            },
            flagged_indices=flagged,
        )

    w = raw.loc[valid_mask].to_numpy(dtype=float)
    deff, n_eff = kish_deff(w)
    cv_w = float(np.sqrt(max(0.0, deff - 1.0)))
    gini = gini_coefficient(w)
    top1 = _top_share(w, 0.01)
    top5 = _top_share(w, 0.05)

    w_min = float(np.min(w))
    w_max = float(np.max(w))
    w_med = float(np.median(w))
    max_min = float(w_max / w_min) if w_min > 0 else float("inf")
    max_med = float(w_max / w_med) if w_med > 0 else float("inf")

    invalid_share = n_invalid / n_total if n_total > 0 else 0.0
    notes: list[str] = [
        "Kish's DEFF_w = 1 + CV^2(w) captures variance inflation from unequal weights only — "
        "not full clustering/stratification design effects unless PSU and outcome are supplied. "
        "Surveys that oversample small states on purpose also have a high DEFF_w."
    ]
    if n_invalid > 0:
        notes.append(
            f"Found {n_invalid} invalid weights (missing={int(missing_mask.sum())}, "
            f"zero={int(zero_mask.sum())}, negative={int(neg_mask.sum())}, "
            f"infinite={int(inf_mask.sum())}, unparseable={int(unparseable_mask.sum())})."
        )
    if max_med >= 10.0:
        notes.append(
            f"Largest weight is {max_med:.1f}x the median weight; consider inspecting or "
            "trimming extreme weights if justified by the survey design."
        )

    # Optional stratum breakdown
    tables: dict[str, list[dict[str, Any]]] = {}
    worst_stratum_deff = deff
    if strata_col and strata_col in df.columns:
        stratum_rows: list[dict[str, Any]] = []
        valid_df = pd.DataFrame(
            {"w": w, "stratum": df.loc[valid_mask, strata_col].astype(str).to_numpy()}
        )
        for s_name, grp in valid_df.groupby("stratum", observed=True):
            sw = grp["w"].to_numpy(dtype=float)
            s_deff, s_neff = kish_deff(sw)
            s_med = float(np.median(sw))
            worst_stratum_deff = max(worst_stratum_deff, s_deff)
            stratum_rows.append(
                {
                    "stratum": str(s_name),
                    "n": int(sw.size),
                    "deff_w": round(s_deff, 3),
                    "n_eff": round(s_neff, 1),
                    "efficiency_pct": round(100.0 * s_neff / sw.size, 1),
                    "max_to_median": round(float(np.max(sw) / s_med), 2) if s_med > 0 else None,
                }
            )
        tables["stratum_weights"] = sorted(stratum_rows, key=lambda r: r["deff_w"], reverse=True)
        if worst_stratum_deff >= 3.5 and deff < 3.5:
            notes.append(
                f"Global DEFF_w looks moderate ({deff:.2f}), but a stratum reaches "
                f"DEFF_w = {worst_stratum_deff:.2f}; inspect stratum_weights table."
            )

    # Optional cluster ICC & cluster DEFF
    icc_info: dict[str, Any] | None = None
    if psu_col and outcome_col and psu_col in df.columns and outcome_col in df.columns:
        outcome = df[outcome_col].mask(sentinel_mask(df[outcome_col], sentinels))
        units = df[household_col] if household_col and household_col in df.columns else None
        icc_info = cluster_icc(outcome, df[psu_col], units=units)
        if icc_info.get("status") == "OK":
            if icc_info["one_row_per_household"]:
                notes.append(
                    f"'{outcome_col}' is a household answer repeated on each member's row, so the "
                    f"ICC uses one row per household ({icc_info['n_obs']:,} households)."
                )
            elif units is None:
                pair = pd.DataFrame({"g": df[psu_col], "y": outcome}).dropna()
                if len(pair) and pair.duplicated(keep=False).mean() > 0.5:
                    notes.append(
                        f"Most '{outcome_col}' values repeat inside the same cluster. If this is a "
                        "person-level file with household answers, set household_col; otherwise "
                        "the ICC is overstated."
                    )
            notes.append(
                f"Cluster ICC for '{outcome_col}' across {icc_info['n_clusters']} PSUs is "
                f"{icc_info['icc_clipped']:.3f} (approx. cluster DEFF = "
                f"{icc_info['deff_cluster_approx']:.2f})."
            )

    # Status logic
    if deff >= 3.5 or invalid_share > 0.05:
        status = "FAIL"
    elif deff >= 2.0 or worst_stratum_deff >= 3.5 or n_invalid > 0 or max_med >= 10.0:
        status = "WARNING"
    else:
        status = "PASS"

    score = _weight_score(deff, invalid_share)
    eff_pct = 100.0 * n_eff / n_valid
    summary = (
        f"Unequal weights leave {n_valid:,} interviews with the precision of {n_eff:,.0f} "
        "equally weighted ones."
    )
    notes.insert(
        0,
        f"Kish DEFF_w = {deff:.2f}, efficiency {eff_pct:.1f}%, Gini coefficient of the "
        f"weights {gini:.3f}.",
    )

    metrics: dict[str, Any] = {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "missing_count": int(missing_mask.sum()),
        "zero_count": int(zero_mask.sum()),
        "negative_count": int(neg_mask.sum()),
        "infinite_count": int(inf_mask.sum()),
        "unparseable_count": int(unparseable_mask.sum()),
        "deff_w": round(deff, 3),
        "cv_weights": round(cv_w, 3),
        "n_eff": round(n_eff, 1),
        "efficiency_pct": round(eff_pct, 1),
        "gini": round(gini, 4),
        "top_1pct_share": round(top1, 4),
        "top_5pct_share": round(top5, 4),
        "max_to_min": round(max_min, 2) if np.isfinite(max_min) else None,
        "max_to_median": round(max_med, 2) if np.isfinite(max_med) else None,
    }
    if icc_info and icc_info.get("status") == "OK":
        metrics["cluster_icc"] = icc_info["icc_clipped"]
        metrics["deff_cluster_approx"] = icc_info["deff_cluster_approx"]

    return CheckResult(
        name="survey_weights",
        category="Sampling Weights",
        status=status,
        score=score,
        summary=summary,
        metrics=metrics,
        tables=tables,
        flagged_indices=flagged,
        notes=notes,
    )
