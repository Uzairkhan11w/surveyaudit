"""Tests for missingness, coded sentinels, and leak-free CV MAR detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from surveyaudit.missingness import audit_missingness, sentinel_mask


def test_sentinel_mask_catches_codes_and_preserves_valid_99() -> None:
    s_age = pd.Series([25, 99, -99, 999, np.nan, 40])
    m_age = sentinel_mask(s_age)
    assert list(m_age) == [False, False, True, True, False, False]

    s_txt = pd.Series(["Yes", " dk ", "Refused", "N/A", "", "No", None])
    m_txt = sentinel_mask(s_txt)
    assert list(m_txt) == [False, True, True, True, True, False, False]


def test_missingness_distinguishes_mcar_vs_planted_mar() -> None:
    rng = np.random.default_rng(42)
    n = 600
    age = rng.integers(18, 75, size=n)
    region = rng.choice(["north", "south"], size=n)

    # True MCAR: completely random 25% missingness
    y_mcar = rng.normal(100, 15, size=n)
    y_mcar[rng.random(n) < 0.25] = np.nan

    # Planted MAR: older respondents in "south" strongly skip reporting income
    prob_miss = np.where((region == "south") & (age >= 50), 0.78, 0.08)
    y_mar = rng.normal(5000, 800, size=n)
    y_mar[rng.random(n) < prob_miss] = np.nan

    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "age": age,
            "region": region,
            "random_col": y_mcar,
            "income_mar": y_mar,
        }
    )
    df_orig = df.copy()

    res = audit_missingness(df, id_col="id", random_state=42)
    # Input DataFrame must never be mutated
    pd.testing.assert_frame_equal(df, df_orig)

    mar_map = {r["column"]: r for r in res.tables["mar_predictability"]}
    assert mar_map["random_col"]["cv_auc"] < 0.62
    assert not mar_map["random_col"]["evidence_against_mcar"]
    assert mar_map["income_mar"]["cv_auc"] > 0.75
    assert mar_map["income_mar"]["evidence_against_mcar"]
    assert any("MNAR" in n for n in res.notes)
