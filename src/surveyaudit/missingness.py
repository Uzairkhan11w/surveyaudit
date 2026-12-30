"""Missingness, coded-sentinel detection, and leak-free CV MAR diagnostics.

Why missingness checks matter:
    Surveys frequently hide missing answers inside codes like -99, 999, "DK",
    or "Refused". Beyond counting blanks, we test whether missingness is
    predictable from other observed columns (evidence against MCAR — i.e.,
    likely Missing At Random / systematic non-response).

Leakage guard:
    All imputers, scalers, and one-hot encoders sit strictly inside an
    sklearn Pipeline evaluated via StratifiedKFold cross-validation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from surveyaudit.config import DEFAULT_SENTINELS
from surveyaudit.results import CheckResult
from surveyaudit.stats_utils import count_of

# scikit-learn is imported where it is used: it is slow to load, above all in a browser.
if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline


def _numeric_code_hits(values: pd.Series, codes: set[float]) -> pd.Series:
    """Mark numeric codes; a positive code must sit well above every ordinary value."""
    hits = values.isin(codes)
    positive = {c for c in codes if c > 0}
    if positive and hits.any():
        ordinary = values[~values.isin(codes) & np.isfinite(values.astype(float))]
        top = float(ordinary.max()) if len(ordinary) else 0.0
        plausible = {c for c in positive if c <= 2.0 * top}
        if plausible:
            hits &= ~values.isin(plausible)
    return hits


def sentinel_mask(series: pd.Series, sentinels: tuple[Any, ...] = DEFAULT_SENTINELS) -> pd.Series:
    """Return a boolean mask marking coded missing-value sentinels (excluding NaN)."""
    numeric_sentinels = {
        float(s) for s in sentinels if isinstance(s, (int, float)) and not isinstance(s, bool)
    }
    text_sentinels = {str(s).strip().lower() for s in sentinels if isinstance(s, str)}

    mask = pd.Series(False, index=series.index)
    non_null = series.notna()
    if not non_null.any():
        return mask

    # String matching (only for object/string/category columns)
    if pd.api.types.is_bool_dtype(series):
        return mask

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        norm_str = series.astype(str).str.strip().str.lower()
        str_hit = non_null & norm_str.isin(text_sentinels)
        mask = mask | str_hit

        if numeric_sentinels:
            coerced = pd.to_numeric(series, errors="coerce")
            num_hit = non_null & coerced.notna() & _numeric_code_hits(coerced, numeric_sentinels)
            mask = mask | num_hit
    elif pd.api.types.is_numeric_dtype(series) and numeric_sentinels:
        num_hit = non_null & _numeric_code_hits(series, numeric_sentinels)
        mask = mask | num_hit

    return mask


def dk_refusal_mask(series: pd.Series) -> pd.Series:
    """Identify explicit Don't Know / Refused text tokens in a column."""
    tokens = {"dk", "don't know", "dont know", "refused", "refuse", "no response"}
    if not (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return pd.Series(False, index=series.index)
    return series.notna() & series.astype(str).str.strip().str.lower().isin(tokens)


def build_missing_matrix(
    df: pd.DataFrame,
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (nan_mask_df, sentinel_mask_df) without mutating `df`."""
    nan_df = df.isna()
    sent_df = pd.DataFrame(
        {col: sentinel_mask(df[col], sentinels=sentinels) for col in df.columns},
        index=df.index,
    )
    return nan_df, sent_df


def _build_mar_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    random_state: int,
) -> Pipeline:
    """Construct a leak-free preprocessing + logistic regression pipeline."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=500, C=1.0, random_state=random_state)),
        ]
    )


def _mar_predictability_check(
    df: pd.DataFrame,
    total_missing_df: pd.DataFrame,
    target_col: str,
    exclude_cols: set[str],
    random_state: int = 42,
) -> dict[str, Any] | None:
    """Test whether missingness in `target_col` is predictable from other columns (CV AUC)."""
    if len(df) > 20_000:  # plenty to estimate an AUC, and keeps national files fast
        df = df.sample(20_000, random_state=random_state)
        total_missing_df = total_missing_df.loc[df.index]
    y = total_missing_df[target_col].astype(int).to_numpy()
    n_miss = int(y.sum())
    n_obs = int(len(y) - n_miss)
    miss_rate = n_miss / len(y) if len(y) > 0 else 0.0

    if not (0.05 <= miss_rate <= 0.95) or n_miss < 20 or n_obs < 20:
        return None

    candidate_cols = [c for c in df.columns if c != target_col and c not in exclude_cols]
    num_cols: list[str] = []
    cat_cols: list[str] = []

    X_raw = df[candidate_cols].copy()
    # Replace coded missingness with NaN inside predictors only on this copy
    X_raw = X_raw.mask(total_missing_df[candidate_cols])

    for col in candidate_cols:
        s = X_raw[col]
        if not pd.api.types.is_numeric_dtype(s):  # one "unknown" should not hide an age column
            as_num = pd.to_numeric(s, errors="coerce")
            if as_num.notna().sum() >= 0.9 * max(1, s.notna().sum()):
                X_raw[col] = s = as_num
        if s.notna().sum() < 10 or s.nunique(dropna=True) < 2:
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            num_cols.append(col)
        elif s.nunique(dropna=True) <= 50:
            X_raw[col] = s.astype("object")
            cat_cols.append(col)

    if not num_cols and not cat_cols:
        return None

    n_splits = min(5, n_miss, n_obs)
    if n_splits < 2:
        return None

    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    pipe = _build_mar_pipeline(num_cols, cat_cols, random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    X_model = X_raw[num_cols + cat_cols]
    scores = cross_val_predict(pipe, X_model, y, cv=cv, method="decision_function")
    # Rank inside each held-out fold, then average: the same AUC you get by scoring folds apart.
    aucs = []
    for _, test in cv.split(X_model, y):
        pos, neg = scores[test][y[test] == 1], scores[test][y[test] == 0]
        aucs.append(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))
    mean_auc = float(np.mean(aucs))
    p_value = float(mannwhitneyu(scores[y == 1], scores[y == 0], alternative="greater").pvalue)
    systematic = bool(mean_auc >= 0.65 and p_value < 0.01)

    # Fit once strictly for descriptive top-predictor interpretation (not used for AUC!)
    top_predictors: list[str] = []
    if systematic:
        pipe.fit(X_model, y)
        # Rank whole questions, not single categories, by how much each one moves the score.
        parts = pipe.named_steps["pre"].transform(X_model) * pipe.named_steps["clf"].coef_[0]
        owners = list(num_cols)
        if cat_cols:
            encoder = pipe.named_steps["pre"].named_transformers_["cat"].named_steps["onehot"]
            for col, cats in zip(cat_cols, encoder.categories_):
                owners += [col] * len(cats)
        spread = {c: parts[:, [o == c for o in owners]].sum(axis=1).std() for c in set(owners)}
        top_predictors = sorted(spread, key=spread.get, reverse=True)[:3]

    return {
        "column": target_col,
        "missing_pct": round(100.0 * miss_rate, 1),
        "cv_auc": round(mean_auc, 3),
        "cv_auc_sd": round(float(np.std(aucs, ddof=0)), 3),
        "p_value": round(p_value, 5),
        "evidence_against_mcar": systematic,
        "top_predictors": ", ".join(top_predictors) if top_predictors else "-",
    }


def audit_missingness(
    df: pd.DataFrame,
    id_col: str | None = None,
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS,
    row_dropout_threshold: float = 0.50,
    max_mar_cols: int = 8,
    random_state: int = 42,
) -> CheckResult:
    """Audit NaN values, coded sentinels, partial-interview dropouts, and MAR predictability."""
    if len(df) == 0 or len(df.columns) == 0:
        return CheckResult(
            name="missingness",
            category="Completeness & Missingness",
            status="SKIPPED",
            score=None,
            summary="Dataset is empty; missingness audit skipped.",
        )

    nan_df, sent_df = build_missing_matrix(df, sentinels=sentinels)
    total_missing_df = nan_df | sent_df
    n_rows, n_cols = df.shape

    col_rows: list[dict[str, Any]] = []
    for col in df.columns:
        n_nan = int(nan_df[col].sum())
        n_sent = int(sent_df[col].sum())
        n_tot = int(total_missing_df[col].sum())
        col_rows.append(
            {
                "column": col,
                "nan_count": n_nan,
                "sentinel_count": n_sent,
                "total_missing": n_tot,
                "missing_pct": round(100.0 * n_tot / n_rows, 2),
            }
        )
    col_rows.sort(key=lambda r: r["missing_pct"], reverse=True)

    overall_miss_pct = float(100.0 * total_missing_df.to_numpy().sum() / (n_rows * n_cols))
    total_sentinel_cells = int(sent_df.to_numpy().sum())

    row_miss_frac = total_missing_df.mean(axis=1)
    dropout_mask = row_miss_frac >= row_dropout_threshold
    flagged_indices = list(df.index[dropout_mask])

    # Leak-free MAR predictability checks on the top highest-missing eligible columns
    exclude_cols = {id_col} if id_col else set()
    mar_rows: list[dict[str, Any]] = []
    for row in col_rows:
        if len(mar_rows) >= max_mar_cols:
            break
        if row["column"] in exclude_cols:
            continue
        res_mar = _mar_predictability_check(
            df,
            total_missing_df,
            target_col=row["column"],
            exclude_cols=exclude_cols,
            random_state=random_state,
        )
        if res_mar is not None:
            mar_rows.append(res_mar)

    n_non_mcar = sum(1 for r in mar_rows if r["evidence_against_mcar"])
    max_col_miss = col_rows[0]["missing_pct"] if col_rows else 0.0

    # -99 inside a numeric column silently drags every mean, so one is already too many.
    # A written "Refused" is ordinary fieldwork unless it piles up in one question.
    with_codes = [c for c in df.columns if sent_df[c].any()]
    numeric_like = [c for c in with_codes if pd.to_numeric(df[c], errors="coerce").notna().any()]
    hidden_codes = int(sent_df[numeric_like].to_numpy().sum()) if numeric_like else 0
    refusal_heavy = bool((sent_df.mean() >= 0.05).any())

    notes: list[str] = [
        "MAR check uses leak-free 5-fold Stratified CV (imputers/encoders fit inside each fold). "
        "It detects evidence against MCAR, but cannot rule out MNAR "
        "(missingness caused by the unobserved value itself)."
    ]
    if total_sentinel_cells > 0:
        notes.append(
            f"{total_sentinel_cells} cells hold a missing-value code rather than an answer; "
            f"{hidden_codes} of them are numbers such as -99 that would distort averages."
        )
    if n_non_mcar > 0:
        flagged_cols = ", ".join(r["column"] for r in mar_rows if r["evidence_against_mcar"])
        notes.append(
            f"Systematic missingness signal (CV AUC >= 0.65, p < 0.01) in: {flagged_cols}."
        )

    if overall_miss_pct >= 20.0 or len(flagged_indices) / n_rows >= 0.10:
        status = "FAIL"
    elif (
        overall_miss_pct >= 5.0
        or max_col_miss >= 25.0
        or hidden_codes > 0
        or refusal_heavy
        or n_non_mcar > 0
        or len(flagged_indices) > 0
    ):
        status = "WARNING"
    else:
        status = "PASS"

    score = max(
        0.0,
        100.0 - overall_miss_pct * 3.0 - n_non_mcar * 4.0 - (len(flagged_indices) / n_rows) * 40.0,
    )
    score = round(score, 2)

    parts = [f"{overall_miss_pct:.1f}% of cells are missing."]
    if hidden_codes:
        parts.append(f"{count_of(hidden_codes, 'cell holds', 'cells hold')} a code such as -99.")
    if n_non_mcar:
        parts.append(
            f"Skipping follows a pattern in {count_of(n_non_mcar, 'question')}: "
            "other answers predict who skipped."
        )
    if flagged_indices:
        parts.append(
            f"{count_of(len(flagged_indices), 'row is', 'rows are')} at least "
            f"{int(row_dropout_threshold * 100)}% empty."
        )
    summary = " ".join(parts)

    tables: dict[str, list[dict[str, Any]]] = {"missing_by_column": col_rows}
    if mar_rows:
        tables["mar_predictability"] = mar_rows

    return CheckResult(
        name="missingness",
        category="Completeness & Missingness",
        status=status,
        score=score,
        summary=summary,
        metrics={
            "overall_missing_pct": round(overall_miss_pct, 2),
            "total_sentinel_cells": total_sentinel_cells,
            "hidden_numeric_codes": hidden_codes,
            "max_column_missing_pct": max_col_miss,
            "n_dropout_rows": len(flagged_indices),
            "n_mar_columns_tested": len(mar_rows),
            "n_non_mcar_columns": n_non_mcar,
        },
        tables=tables,
        flagged_indices=flagged_indices,
        notes=notes,
    )
