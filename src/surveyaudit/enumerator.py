"""Enumerator / field-interviewer anomaly diagnostics with BH-FDR & stratum checks.

Ethical & statistical guardrails:
    1. All findings are labeled "Statistical Review Flags — NOT Proof of Fraud".
    2. Enumerators with fewer than `min_enumerator_n` interviews are shown in the
       workload table but excluded from hypothesis tests.
    3. Benjamini–Hochberg FDR controls false discoveries when scanning many
       enumerators across multiple metrics simultaneously.
    4. When `strata_col` is supplied, every flagged anomaly is re-checked ONLY
       within the strata where that enumerator worked, distinguishing genuine
       district/area differences from interviewer-specific anomalies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu

from surveyaudit.config import DEFAULT_SENTINELS
from surveyaudit.hfc import duplicate_fingerprint_mask, straightlining_mask
from surveyaudit.missingness import build_missing_matrix, dk_refusal_mask
from surveyaudit.results import CheckResult
from surveyaudit.stats_utils import benjamini_hochberg
from surveyaudit.weights import cluster_icc


def _binary_rate_pvalue(
    in_flag: int,
    in_total: int,
    out_flag: int,
    out_total: int,
) -> float:
    """Compare two binary rates using Fisher exact (sparse cells) or chi-square."""
    table = np.array(
        [
            [in_flag, in_total - in_flag],
            [out_flag, out_total - out_flag],
        ],
        dtype=float,
    )
    if np.any(table < 0) or in_total == 0 or out_total == 0:
        return 1.0
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    total = float(table.sum())
    if total == 0.0:
        return 1.0
    expected = (row_sums @ col_sums) / total
    if np.any(expected < 5.0):
        _, pval = fisher_exact(table, alternative="two-sided")
        return float(pval)
    _, pval, _, _ = chi2_contingency(table, correction=False)
    return float(pval)


def _numeric_diff_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (two-sided Mann–Whitney p-value, approximate Hedges' g effect size)."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return 1.0, 0.0
    if (
        float(np.std(a)) == 0.0
        and float(np.std(b)) == 0.0
        and float(np.mean(a)) == float(np.mean(b))
    ):
        return 1.0, 0.0
    _, pval = mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = a.size, b.size
    var_pool = ((n1 - 1) * np.var(a, ddof=1) + (n2 - 1) * np.var(b, ddof=1)) / max(1, n1 + n2 - 2)
    sd_pool = float(np.sqrt(max(0.0, var_pool)))
    if sd_pool == 0.0:
        g = 0.0
    else:
        d = (float(np.mean(a)) - float(np.mean(b))) / sd_pool
        j = 1.0 - 3.0 / max(1.0, 4.0 * (n1 + n2 - 2) - 1.0)
        g = float(d * j)
    return float(pval), g


def audit_enumerators(
    df: pd.DataFrame,
    enumerator_col: str,
    id_col: str | None = None,
    strata_col: str | None = None,
    duration_col: str | None = None,
    outcome_col: str | None = None,
    battery_cols: list[str] | None = None,
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS,
    min_enumerator_n: int = 15,
    fdr_alpha: float = 0.05,
) -> CheckResult:
    """Compare enumerator workloads, quality metrics, and statistical review flags."""
    if enumerator_col not in df.columns:
        return CheckResult(
            name="enumerator_anomalies",
            category="Enumerator & Field Checks",
            status="SKIPPED",
            score=None,
            summary=f"Enumerator column '{enumerator_col}' was not found in the dataset.",
        )

    enum_s = df[enumerator_col].astype("object")
    counts = enum_s.value_counts(dropna=True)
    eligible_enums = [e for e, cnt in counts.items() if int(cnt) >= min_enumerator_n]

    notes: list[str] = [
        "Statistical Review Flags — NOT proof of fraud. Enumerator differences can reflect "
        "assigned neighborhoods, language barriers, or difficult respondents; always verify "
        "with supervisor back-checks."
    ]

    if len(eligible_enums) < 2:
        return CheckResult(
            name="enumerator_anomalies",
            category="Enumerator & Field Checks",
            status="SKIPPED",
            score=None,
            summary=(
                f"Need at least 2 enumerators with >= {min_enumerator_n} interviews for "
                f"comparison (found {len(eligible_enums)})."
            ),
            notes=notes,
        )

    # Precompute row-level indicators without mutating df
    nan_df, sent_df = build_missing_matrix(df, sentinels=sentinels)
    row_miss_rate = (nan_df | sent_df).mean(axis=1)
    dk_any = pd.DataFrame({c: dk_refusal_mask(df[c]) for c in df.columns}, index=df.index).any(
        axis=1
    )

    excl = {c for c in (id_col, enumerator_col, duration_col) if c is not None}
    dup_fp = duplicate_fingerprint_mask(df, exclude_cols=excl)
    straight = (
        straightlining_mask(df, battery_cols)
        if battery_cols
        else pd.Series(False, index=df.index)
    )
    dur_num = (
        pd.to_numeric(df[duration_col], errors="coerce")
        if duration_col and duration_col in df.columns
        else None
    )
    out_num = (
        pd.to_numeric(df[outcome_col], errors="coerce")
        if outcome_col and outcome_col in df.columns
        else None
    )

    has_strata = bool(strata_col and strata_col in df.columns)
    eligible_mask = enum_s.isin(eligible_enums)

    # Run leave-one-enumerator-out tests on all eligible enumerators
    raw_tests: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for enum_id, cnt in counts.items():
        n_int = int(cnt)
        m_e = enum_s == enum_id
        is_low = n_int < min_enumerator_n

        row_info: dict[str, Any] = {
            "enumerator": str(enum_id),
            "n_interviews": n_int,
            "missing_rate_pct": round(float(100.0 * row_miss_rate.loc[m_e].mean()), 2),
            "dk_refusal_pct": round(float(100.0 * dk_any.loc[m_e].mean()), 2),
            "duplicate_fp_pct": round(float(100.0 * dup_fp.loc[m_e].mean()), 2),
            "straightline_pct": (
                round(float(100.0 * straight.loc[m_e].mean()), 2) if battery_cols else None
            ),
            "median_duration": (
                round(float(dur_num.loc[m_e].median()), 2)
                if dur_num is not None and dur_num.loc[m_e].notna().any()
                else None
            ),
            "outcome_mean": (
                round(float(out_num.loc[m_e].mean()), 2)
                if out_num is not None and out_num.loc[m_e].notna().any()
                else None
            ),
            "low_n_excluded": is_low,
            "n_fdr_flags": 0,
        }
        summary_rows.append(row_info)

        if is_low:
            continue

        m_rest = eligible_mask & ~m_e
        e_strata = set(df.loc[m_e, strata_col].dropna()) if has_strata else set()
        m_rest_stratum = (
            m_rest & df[strata_col].isin(e_strata) if has_strata and e_strata else None
        )

        # Binary quality tests: DK/Refusal, Duplicate fingerprint, Straightlining
        binary_metrics: list[tuple[str, pd.Series]] = [
            ("dk_refusal_rate", dk_any),
            ("duplicate_fp_rate", dup_fp),
        ]
        if battery_cols and len(battery_cols) >= 3:
            binary_metrics.append(("straightline_rate", straight))

        for m_name, b_series in binary_metrics:
            in_hits = int(b_series.loc[m_e].sum())
            out_hits = int(b_series.loc[m_rest].sum())
            in_rate = in_hits / n_int
            out_rate = out_hits / int(m_rest.sum())
            pval = _binary_rate_pvalue(in_hits, n_int, out_hits, int(m_rest.sum()))
            # Only care about *worse* (higher) error rates for supervisor flagging
            is_worse = in_rate > out_rate + 1e-12
            within_p = None
            if m_rest_stratum is not None and int(m_rest_stratum.sum()) >= min_enumerator_n:
                within_p = _binary_rate_pvalue(
                    in_hits,
                    n_int,
                    int(b_series.loc[m_rest_stratum].sum()),
                    int(m_rest_stratum.sum()),
                )
            raw_tests.append(
                {
                    "enumerator": str(enum_id),
                    "metric": m_name,
                    "enum_value": round(100.0 * in_rate, 2),
                    "peer_value": round(100.0 * out_rate, 2),
                    "effect_size": round(100.0 * (in_rate - out_rate), 2),
                    "p_value": pval,
                    "within_stratum_p": None if within_p is None else round(within_p, 5),
                    "direction_note": "higher_than_peers" if is_worse else "lower_than_peers",
                    "actionable": is_worse,
                }
            )

        # Continuous metrics: duration and outcome
        for m_name, num_s in (("duration", dur_num), ("outcome", out_num)):
            if num_s is None:
                continue
            a = num_s.loc[m_e].dropna().to_numpy(dtype=float)
            b = num_s.loc[m_rest].dropna().to_numpy(dtype=float)
            if a.size < 5 or b.size < 5:
                continue
            pval, hedges_g = _numeric_diff_test(a, b)
            within_p = None
            if m_rest_stratum is not None:
                b_strat = num_s.loc[m_rest_stratum].dropna().to_numpy(dtype=float)
                if b_strat.size >= min_enumerator_n:
                    within_p, _ = _numeric_diff_test(a, b_strat)
            raw_tests.append(
                {
                    "enumerator": str(enum_id),
                    "metric": m_name,
                    "enum_value": round(float(np.mean(a)), 2),
                    "peer_value": round(float(np.mean(b)), 2),
                    "effect_size": round(hedges_g, 3),
                    "p_value": pval,
                    "within_stratum_p": None if within_p is None else round(within_p, 5),
                    "direction_note": (
                        "shorter_than_peers"
                        if m_name == "duration" and np.mean(a) < np.mean(b)
                        else (
                            "lower_than_peers"
                            if np.mean(a) < np.mean(b)
                            else "higher_than_peers"
                        )
                    ),
                    "actionable": True,
                }
            )

    # Apply Benjamini-Hochberg FDR across all executed tests
    pvals = [t["p_value"] for t in raw_tests]
    qvals = benjamini_hochberg(pvals)
    flagged_tests: list[dict[str, Any]] = []
    flag_counts_by_enum: dict[str, int] = {}

    for test, qv in zip(raw_tests, qvals):
        q_float = float(qv) if np.isfinite(qv) else 1.0
        test["q_value"] = round(q_float, 5)
        test["p_value"] = round(float(test["p_value"]), 5)
        # Duration flags matter when meaningfully faster or shifted; binary flags when worse
        sig_effect = True
        if test["metric"] in ("duration", "outcome"):
            sig_effect = abs(test["effect_size"]) >= 0.35
        confounded = (
            test["within_stratum_p"] is not None and test["within_stratum_p"] >= fdr_alpha
        )
        test["likely_stratum_confounded"] = bool(confounded)
        if q_float < fdr_alpha and test["actionable"] and sig_effect and not confounded:
            flagged_tests.append(test)
            e_key = test["enumerator"]
            flag_counts_by_enum[e_key] = flag_counts_by_enum.get(e_key, 0) + 1
        elif q_float < fdr_alpha and test["actionable"] and sig_effect and confounded:
            notes.append(
                f"Enumerator '{test['enumerator']}' differed globally on '{test['metric']}' "
                f"(q={q_float:.4f}), but NOT within matched strata "
                f"(p={test['within_stratum_p']:.3f}) — likely district/area confounding."
            )

    for row in summary_rows:
        row["n_fdr_flags"] = flag_counts_by_enum.get(row["enumerator"], 0)
    summary_rows.sort(key=lambda r: (r["n_fdr_flags"], r["n_interviews"]), reverse=True)

    # Enumerator ICC for outcome (and duration) — measures interviewer effect!
    icc_outcome = None
    if out_num is not None:
        icc_res = cluster_icc(out_num.loc[eligible_mask], enum_s.loc[eligible_mask])
        if icc_res.get("status") == "OK":
            icc_outcome = icc_res["icc_clipped"]
            notes.append(
                f"Enumerator ICC on '{outcome_col}' is {icc_outcome:.3f} "
                "(values above ~0.10 suggest substantial interviewer or assignment effects)."
            )

    flagged_enums = sorted(flag_counts_by_enum.keys())
    flagged_indices = list(df.index[enum_s.astype(str).isin(flagged_enums)])

    n_low_excluded = sum(1 for r in summary_rows if r["low_n_excluded"])
    if n_low_excluded > 0:
        notes.append(
            f"{n_low_excluded} enumerator(s) with < {min_enumerator_n} interviews were excluded "
            "from significance tests to avoid underpowered false alarms."
        )

    if len(flagged_enums) >= 2:
        status = "FAIL"
    elif len(flagged_enums) == 1 or (icc_outcome is not None and icc_outcome >= 0.15):
        status = "WARNING"
    else:
        status = "PASS"

    score = round(
        max(0.0, 100.0 - len(flagged_tests) * 15.0 - max(0.0, (icc_outcome or 0.0) - 0.05) * 80.0),
        2,
    )
    summary = (
        f"Audited {len(eligible_enums)} eligible enumerators ({len(raw_tests)} BH-FDR tests at "
        f"alpha={fdr_alpha}): {len(flagged_enums)} enumerator(s) raised "
        f"{len(flagged_tests)} statistical review flag(s)."
    )

    tables: dict[str, list[dict[str, Any]]] = {"enumerator_summary": summary_rows}
    if flagged_tests:
        tables["enumerator_flags"] = flagged_tests

    return CheckResult(
        name="enumerator_anomalies",
        category="Enumerator & Field Checks",
        status=status,
        score=score,
        summary=summary,
        metrics={
            "n_enumerators_total": int(counts.size),
            "n_enumerators_eligible": len(eligible_enums),
            "n_low_n_excluded": n_low_excluded,
            "n_tests_run": len(raw_tests),
            "n_flagged_enumerators": len(flagged_enums),
            "n_fdr_flags": len(flagged_tests),
            "enumerator_icc_outcome": icc_outcome,
        },
        tables=tables,
        flagged_indices=flagged_indices,
        notes=notes,
    )
