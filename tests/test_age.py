"""Exact mathematical proofs and edge-case tests for age-heaping indices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from surveyaudit.age import audit_age, myers_blended_index, whipple_index, whipple_quality_label


def _expand_counts(age_to_count: dict[int, int]) -> np.ndarray:
    """Expand an {age: count} map into a flat individual-level array."""
    parts = [np.full(count, age, dtype=int) for age, count in age_to_count.items()]
    return np.concatenate(parts) if parts else np.array([], dtype=int)


def test_whipple_exact_100_on_linear_declining_population() -> None:
    # P(age) = 200 - age -> strictly declining, zero heaping!
    ages = _expand_counts({age: 200 - age for age in range(0, 100)})
    val, n_band = whipple_index(ages, age_range=(23, 62))
    assert n_band == sum(200 - age for age in range(23, 63))
    assert val == pytest.approx(100.0, abs=1e-9)
    assert whipple_quality_label(val) == "Highly Accurate"


def test_whipple_exact_500_when_all_end_in_0_or_5() -> None:
    ages = np.array([25, 30, 35, 40, 45, 50, 55, 60] * 25)
    val, n_band = whipple_index(ages)
    assert n_band == 200
    assert val == pytest.approx(500.0, abs=1e-9)
    assert whipple_quality_label(val) == "Very Rough"


def test_whipple_rejects_invalid_band_length() -> None:
    with pytest.raises(ValueError, match="divisible by 5"):
        whipple_index(np.array([25, 30, 35]), age_range=(23, 60))


def test_myers_exact_zero_on_linear_declining_population() -> None:
    # Algebraic invariance check:
    # With Shryock-Siegel weights (d+1) on 10..79 and (9-d) on 20..89,
    # mean age is exactly 49.0 for every terminal digit 0..9.
    ages = _expand_counts({age: 150 - age for age in range(10, 90)})
    val, table, n_span = myers_blended_index(ages, start_age=10, n_decades=7)
    assert n_span == sum(150 - age for age in range(10, 90))
    assert val == pytest.approx(0.0, abs=1e-9)
    for d in range(10):
        assert table[d]["percent"] == pytest.approx(10.0, abs=1e-9)


def test_myers_exact_90_on_single_digit_heaping() -> None:
    ages = np.full(300, 30, dtype=int)
    val, table, _ = myers_blended_index(ages)
    assert val == pytest.approx(90.0, abs=1e-9)
    assert table[0]["percent"] == pytest.approx(100.0, abs=1e-9)


def test_myers_catches_even_digit_heaping_that_whipple_misses() -> None:
    # Heap heavily on digit 4 (ages 24, 34, 44, 54) and 2, zero on 0 or 5!
    ages = np.array([22, 24, 32, 34, 42, 44, 52, 54] * 30)
    w_val, _ = whipple_index(ages)
    m_val, _, _ = myers_blended_index(ages)
    assert w_val == pytest.approx(0.0, abs=1e-9)
    assert whipple_quality_label(w_val) == "Avoidance of 0/5 (Atypical)"
    assert m_val > 50.0


def test_age_handles_float_integers_with_nans_without_false_warning() -> None:
    # Pandas stores int columns with NaN as float64 (e.g., 25.0, 30.0, NaN).
    # Use a deterministic uniform age spread so random sampling variance doesn't flake.
    vals = np.concatenate([np.arange(10, 90, dtype=float)] * 3)
    vals = np.concatenate([vals, np.full(10, np.nan)])
    df = pd.DataFrame({"age": vals})
    res = audit_age(df, "age")
    assert res.metrics["fractional_ages"] == 0
    assert res.metrics["missing_ages"] == 10
    assert res.metrics["whipple_index"] == pytest.approx(100.0, abs=1e-9)
    assert res.metrics["myers_index"] == pytest.approx(0.0, abs=1e-9)
    assert res.status == "PASS"


def test_audit_age_flags_invalid_strings_negatives_and_over_120() -> None:
    df = pd.DataFrame(
        {
            "age": [25, 30, 35, -5, 135, "unknown", 34.5, 41, 52] + list(range(20, 70)) * 3,
        }
    )
    res = audit_age(df, "age")
    assert res.metrics["invalid_range_ages"] == 2
    assert res.metrics["unparseable_ages"] == 1
    assert res.metrics["fractional_ages"] == 1
    assert set(res.flagged_indices) == {3, 4, 5}
    assert res.status in ("WARNING", "FAIL")


def test_audit_age_skips_cleanly_on_empty_or_missing_column() -> None:
    df = pd.DataFrame({"other": [1, 2, 3]})
    assert audit_age(df, "age").status == "SKIPPED"
    assert audit_age(df, "age").score is None

    df_empty = pd.DataFrame({"age": np.array([], dtype=float)})
    assert audit_age(df_empty, "age").status == "SKIPPED"
    assert audit_age(df_empty, "age").score is None
