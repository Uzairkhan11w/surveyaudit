"""Shared statistical helpers used across surveyaudit modules."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, chi2_contingency, fisher_exact, norm, rankdata


def benjamini_hochberg(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Compute Benjamini–Hochberg FDR-adjusted q-values (step-up procedure).

    Given m p-values sorted as p_(1) <= ... <= p_(m):
        q_(i) = min_{j >= i} min(1, (m / j) * p_(j))

    Why we use this:
        Testing 30 enumerators across multiple metrics creates false alarms by
        pure chance. BH-FDR controls the expected proportion of false discoveries.
    """
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return np.array([], dtype=float)

    valid_mask = np.isfinite(p)
    q = np.full(m, np.nan, dtype=float)
    if not np.any(valid_mask):
        return q

    pv = np.clip(p[valid_mask], 0.0, 1.0)
    mv = pv.size
    order = np.argsort(pv)
    sorted_p = pv[order]

    ranks = np.arange(1, mv + 1, dtype=float)
    adjusted = sorted_p * (mv / ranks)
    # Enforce monotonicity from largest rank down to smallest rank
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    out_valid = np.empty(mv, dtype=float)
    out_valid[order] = adjusted
    q[valid_mask] = out_valid
    return q


def robust_modified_z(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute Iglewicz–Hoaglin robust Modified Z-scores using median and MAD.

    Formula:
        M_i = 0.6745 * (x_i - median(x)) / MAD

    When MAD == 0 (more than half the rows share the exact same value),
    returns zeros and mad=0.0 so callers never divide by zero.
    """
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.full(arr.shape, np.nan, dtype=float), 0.0

    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    if mad == 0.0:
        return np.zeros(arr.shape, dtype=float), 0.0

    mz = 0.6745 * (arr - med) / mad
    return mz, mad


def ratio_with_cluster_se(
    numerator: np.ndarray,
    denominator: np.ndarray,
    weights: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
) -> tuple[float, float]:
    """Estimate sum(w*num) / sum(w*den) with a Taylor-linearised standard error.

    Interviews from the same village resemble each other, so treating them as
    independent makes standard errors too small. When `clusters` (PSUs) are given,
    residuals are summed inside each cluster first, which is the standard
    "ultimate cluster" variance used for complex surveys:

        z_i = w_i * (num_i - R * den_i) / sum(w * den)
        Var(R) = m / (m - 1) * sum_c (z_c - mean(z_c))^2,   z_c = sum of z_i in cluster c
    """
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    w = np.ones_like(num) if weights is None else np.asarray(weights, dtype=float)
    total = float(np.sum(w * den))
    if num.size == 0 or total <= 0.0:
        return float("nan"), float("nan")
    ratio = float(np.sum(w * num) / total)
    z = w * (num - ratio * den) / total
    if clusters is not None:
        _, codes = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
        z = np.bincount(codes, weights=z)
    m = z.size
    if m < 2:
        return ratio, float("nan")
    return ratio, float(np.sqrt(m / (m - 1) * np.sum((z - z.mean()) ** 2)))


def compare_rates(
    hits: np.ndarray, in_group: np.ndarray, strata: np.ndarray | None = None
) -> float:
    """Two-sided p-value comparing a yes/no rate in one group against its peers.

    Without strata: chi-square, or Fisher's exact test when an expected count is below 5.
    With strata: Cochran-Mantel-Haenszel, which compares like with like inside every
    district and then combines, so a district difference cannot pass for a group difference.
    """
    hits = np.asarray(hits, dtype=bool)
    grp = np.asarray(in_group, dtype=bool)
    codes = (
        np.zeros(hits.size, dtype=int)
        if strata is None
        else np.unique(np.asarray(strata).astype(str), return_inverse=True)[1]
    )
    k = int(codes.max()) + 1 if codes.size else 0
    n_in = np.bincount(codes, weights=grp, minlength=k)
    n_all = np.bincount(codes, minlength=k).astype(float)
    usable = (n_in > 0) & (n_in < n_all)
    if not usable.any():
        return float("nan")
    a = np.bincount(codes, weights=hits & grp, minlength=k)[usable]
    m = np.bincount(codes, weights=hits, minlength=k)[usable]
    n1, n = n_in[usable], n_all[usable]
    if usable.sum() == 1:
        table = np.array([[a[0], n1[0] - a[0]], [m[0] - a[0], n[0] - n1[0] - m[0] + a[0]]])
        if table.sum(axis=0).min() == 0:
            return 1.0
        expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
        if expected.min() < 5.0:
            return float(fisher_exact(table)[1])
        return float(chi2_contingency(table, correction=False)[1])
    expected_a = n1 * m / n
    var = np.sum(n1 * (n - n1) * m * (n - m) / (n**2 * np.maximum(n - 1, 1)))
    if var <= 0.0:
        return 1.0
    diff = max(0.0, abs(float(np.sum(a - expected_a))) - 0.5)  # continuity correction
    return float(chi2.sf(diff * diff / var, df=1))


def compare_values(
    values: np.ndarray, in_group: np.ndarray, strata: np.ndarray | None = None
) -> tuple[float, float]:
    """Compare a numeric answer in one group against its peers.

    Returns (p, g): the van Elteren stratified Wilcoxon p-value (the ordinary
    Wilcoxon-Mann-Whitney test when there is one stratum) and a within-stratum
    standardised mean difference with Hedges' small-sample correction.
    """
    x = np.asarray(values, dtype=float)
    grp = np.asarray(in_group, dtype=bool)
    keep = np.isfinite(x)
    x, grp = x[keep], grp[keep]
    lab = np.zeros(x.size, dtype=int) if strata is None else np.asarray(strata).astype(str)[keep]
    t_stat = t_var = diff = diff_w = ss = 0.0
    dof = 0
    for h in np.unique(lab):
        m = lab == h
        xh, gh = x[m], grp[m]
        big_n, n1 = xh.size, int(gh.sum())
        n2 = big_n - n1
        if n1 == 0 or n2 == 0:
            continue
        ranks = rankdata(xh)
        _, ties = np.unique(xh, return_counts=True)
        tie_term = float(np.sum(ties**3 - ties)) / max(1, big_n * (big_n - 1))
        wt = 1.0 / (big_n + 1)
        t_stat += wt * (float(ranks[gh].sum()) - n1 * (big_n + 1) / 2)
        t_var += wt * wt * n1 * n2 / 12 * ((big_n + 1) - tie_term)
        a, b = xh[gh], xh[~gh]
        iv = n1 * n2 / big_n
        diff += iv * float(a.mean() - b.mean())
        diff_w += iv
        ss += float(((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum())
        dof += big_n - 2
    if diff_w == 0.0:
        return float("nan"), 0.0
    p = 1.0 if t_var <= 0.0 else float(2.0 * norm.sf(abs(t_stat) / np.sqrt(t_var)))
    sd = np.sqrt(ss / dof) if dof > 0 else 0.0
    g = 0.0 if sd == 0.0 else diff / diff_w / sd * (1.0 - 3.0 / max(1.0, 4.0 * dof - 1.0))
    return p, float(g)


def count_of(n: int, one: str, many: str | None = None) -> str:
    """Write a count with its noun: "1 row", "12 rows"."""
    return f"{n:,} {one if n == 1 else many or one + 's'}"
