"""Enumerator / field-interviewer anomaly diagnostics with BH-FDR & stratum checks.

Ethical & statistical guardrails:
    1. All findings are labeled "Statistical Review Flags — NOT Proof of Fraud".
    2. Enumerators with fewer than `min_enumerator_n` interviews are shown in the
       workload table but excluded from hypothesis tests.
    3. Benjamini–Hochberg FDR controls false discoveries when scanning many
       enumerators across multiple metrics simultaneously.
    4. Like is compared with like. Each interviewer is judged against colleagues who
       worked in the same villages (PSUs) where those overlap, otherwise in the same
       districts, using stratified tests (Cochran-Mantel-Haenszel, van Elteren). This
       is the idea behind Mahalanobis's interpenetrating samples: when two interviewers
       cover the same area, a gap between them is about the interviewers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from surveyaudit.config import DEFAULT_SENTINELS
from surveyaudit.hfc import duplicate_fingerprint_mask, straightlining_mask
from surveyaudit.missingness import build_missing_matrix, dk_refusal_mask, sentinel_mask
from surveyaudit.results import CheckResult
from surveyaudit.stats_utils import benjamini_hochberg, compare_rates, compare_values
from surveyaudit.weights import cluster_icc

# Interviewers differ for ordinary reasons, and with enough interviews any difference turns
# "significant". A flag therefore also needs a gap worth a supervisor's time.
# metric -> (direction that matters: +1 higher, -1 lower, 0 either; smallest gap)
MIN_EFFECT: dict[str, tuple[int, float]] = {
    "dk_refusal_rate": (1, 5.0),  # percentage points above colleagues
    "duplicate_fp_rate": (1, 5.0),
    "straightline_rate": (1, 10.0),
    "duration": (-1, 0.8),  # standard deviations; slower than colleagues is not a problem
    "outcome": (0, 0.5),
}


def _matching_groups(
    df: pd.DataFrame, is_enum: pd.Series, pool: pd.Series, candidates: list[str]
) -> tuple[str | None, pd.Series]:
    """Pick the finest area in which this interviewer can be compared with colleagues.

    Returns (column, rows usable for the comparison). An area is used only if at least
    half of the interviewer's rows fall where a colleague also worked.
    """
    for col in candidates:
        mine = set(df.loc[is_enum, col].dropna())
        shared = mine & set(df.loc[pool & ~is_enum, col].dropna())
        rows = pool & df[col].isin(shared)
        if shared and (rows & is_enum).sum() >= 0.5 * is_enum.sum():
            return col, rows
    return None, pool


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
    psu_col: str | None = None,
    exclude_from_fingerprint: set[str] | None = None,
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
                f"Comparing needs two interviewers with at least {min_enumerator_n} interviews "
                f"each; this file has {len(eligible_enums)}."
            ),
            notes=notes,
        )

    # Precompute row-level indicators without mutating df
    nan_df, sent_df = build_missing_matrix(df, sentinels=sentinels)
    row_miss_rate = (nan_df | sent_df).mean(axis=1)
    dk_any = pd.DataFrame({c: dk_refusal_mask(df[c]) for c in df.columns}, index=df.index).any(
        axis=1
    )

    # Weights and timestamps differ between a copied interview and its source, so they must
    # stay out of the fingerprint or every copy is missed.
    excl = {c for c in (id_col, enumerator_col, duration_col) if c is not None}
    excl |= set(exclude_from_fingerprint or set())
    dup_fp = duplicate_fingerprint_mask(df, exclude_cols=excl)
    straight = (
        straightlining_mask(df, battery_cols) if battery_cols else pd.Series(False, index=df.index)
    )
    dur_num = (
        pd.to_numeric(df[duration_col], errors="coerce")
        if duration_col and duration_col in df.columns
        else None
    )
    out_num = (
        pd.to_numeric(
            df[outcome_col].mask(sentinel_mask(df[outcome_col], sentinels)), errors="coerce"
        )
        if outcome_col and outcome_col in df.columns
        else None
    )

    areas = [c for c in (psu_col, strata_col) if c and c in df.columns]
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
        area_col, matched = _matching_groups(df, m_e, eligible_mask, areas)
        labels = df.loc[matched, area_col].astype(str).to_numpy() if area_col else None
        no_overlap = bool(areas) and area_col is None

        metrics: list[tuple[str, pd.Series, bool]] = [
            ("dk_refusal_rate", dk_any, True),
            ("duplicate_fp_rate", dup_fp, True),
        ]
        if battery_cols and len(battery_cols) >= 3:
            metrics.append(("straightline_rate", straight, True))
        if dur_num is not None:
            metrics.append(("duration", dur_num, False))
        if out_num is not None:
            metrics.append(("outcome", out_num, False))

        for m_name, series, is_rate in metrics:
            mine, peers = series.loc[m_e].dropna(), series.loc[m_rest].dropna()
            if len(mine) < 5 or len(peers) < 5:
                continue
            pool = series.loc[eligible_mask].to_numpy(dtype=float)
            in_all = m_e.loc[eligible_mask].to_numpy()
            local = series.loc[matched].to_numpy(dtype=float)
            in_local = m_e.loc[matched].to_numpy()
            if is_rate:
                crude_p = compare_rates(pool > 0, in_all)
                matched_p = compare_rates(local > 0, in_local, labels)
                effect = 100.0 * float(mine.mean() - peers.mean())
                scale = 100.0
            else:
                crude_p, _ = compare_values(pool, in_all)
                matched_p, effect = compare_values(local, in_local, labels)
                scale = 1.0
            higher = float(mine.mean()) > float(peers.mean())
            raw_tests.append(
                {
                    "enumerator": str(enum_id),
                    "metric": m_name,
                    "enum_value": round(scale * float(mine.mean()), 2),
                    "peer_value": round(scale * float(peers.mean()), 2),
                    "effect_size": round(effect, 3),
                    "p_value": crude_p,
                    "matched_p": matched_p if np.isfinite(matched_p) else 1.0,
                    "matched_on": area_col or ("nothing" if no_overlap else "all interviews"),
                    "direction_note": (
                        "higher_than_peers"
                        if higher
                        else ("shorter_than_peers" if m_name == "duration" else "lower_than_peers")
                    ),
                    "actionable": effect * MIN_EFFECT[m_name][0] >= MIN_EFFECT[m_name][1]
                    if MIN_EFFECT[m_name][0]
                    else abs(effect) >= MIN_EFFECT[m_name][1],
                    "no_overlap": no_overlap,
                }
            )

    # Apply Benjamini-Hochberg FDR across all executed tests
    qvals = benjamini_hochberg([t["matched_p"] for t in raw_tests])
    crude_q = benjamini_hochberg([t["p_value"] for t in raw_tests])
    flagged_tests: list[dict[str, Any]] = []
    flag_counts_by_enum: dict[str, int] = {}

    for test, qv, cq in zip(raw_tests, qvals, crude_q):
        test["q_value"] = round(float(qv) if np.isfinite(qv) else 1.0, 5)
        no_overlap = test.pop("no_overlap")
        actionable = test.pop("actionable")
        crude_effect = abs(test["enum_value"] - test["peer_value"]) > 0
        if test["q_value"] < fdr_alpha and actionable and not no_overlap:
            flagged_tests.append(test)
            key = test["enumerator"]
            flag_counts_by_enum[key] = flag_counts_by_enum.get(key, 0) + 1
        elif cq < fdr_alpha and crude_effect and (no_overlap or test["q_value"] >= fdr_alpha):
            why = (
                "worked where no colleague did, so the area and the interviewer cannot be separated"
                if no_overlap
                else f"but not against colleagues in the same {test['matched_on']} "
                f"(p={test['matched_p']:.3f}) - likely district/area confounding"
            )
            notes.append(
                f"Enumerator '{test['enumerator']}' differed overall on '{test['metric']}' "
                f"(q={cq:.4f}), {why}."
            )
        test["p_value"] = round(float(test["p_value"]), 5)
        test["matched_p"] = round(float(test["matched_p"]), 5)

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
    n_flagged = len(flagged_enums)
    if n_flagged:
        summary = (
            f"{n_flagged} of {len(eligible_enums)} interviewers "
            f"{'differs' if n_flagged == 1 else 'differ'} from colleagues by more than chance "
            "and place explain."
        )
    else:
        summary = (
            f"None of the {len(eligible_enums)} interviewers stands out from colleagues working "
            "in the same places."
        )
    notes.append(
        f"{len(raw_tests)} tests with the false discovery rate held at {fdr_alpha:g} "
        "(Benjamini-Hochberg)."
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
