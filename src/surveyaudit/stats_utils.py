"""Shared statistical helpers used across surveyaudit modules."""

from __future__ import annotations

import numpy as np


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
