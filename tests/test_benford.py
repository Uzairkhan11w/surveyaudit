"""Tests for Decimal digit extraction, Benford suitability guardrails, and conformity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from surveyaudit.benford import (
    BENFORD_PROBS,
    audit_benford,
    benford_suitability,
    benford_test,
    first_significant_digit,
    nigrini_conformity,
)


def test_first_significant_digit_powers_of_ten_exact() -> None:
    # Guard against IEEE 754 log10(1000.0) floating-point rounding bugs.
    assert first_significant_digit(1000.0) == 1
    assert first_significant_digit(1e9) == 1
    assert first_significant_digit(0.001) == 1
    assert first_significant_digit(0.0045) == 4
    assert first_significant_digit(-270.3) == 2
    assert first_significant_digit(0) is None
    assert first_significant_digit(float("nan")) is None
    assert first_significant_digit("not_a_number") is None


def test_nigrini_thresholds() -> None:
    assert nigrini_conformity(0.005) == "Close Conformity"
    assert nigrini_conformity(0.010) == "Acceptable Conformity"
    assert nigrini_conformity(0.014) == "Marginally Acceptable Conformity"
    assert nigrini_conformity(0.020) == "Non-Conformity"


def test_suitability_blocks_age_likert_fixed_stipend_and_small_n() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=500),
            "likert_trust": rng.integers(1, 6, size=500),
            "fixed_stipend": np.concatenate(
                [np.full(400, 1500.0), rng.uniform(50, 8000, size=100)]
            ),
            "tiny_income": rng.lognormal(mean=8.0, sigma=2.0, size=50).tolist() + [np.nan] * 450,
            "narrow_price": rng.uniform(100.0, 250.0, size=500),
        }
    )

    for col in ("age", "likert_trust", "fixed_stipend", "tiny_income", "narrow_price"):
        suit = benford_suitability(df[col], col_name=col)
        assert not suit["suitable"], f"Expected {col} to be rejected by Benford guardrails."

    res = audit_benford(df, ["age", "likert_trust", "fixed_stipend", "tiny_income", "narrow_price"])
    assert res.status == "SKIPPED_UNSUITABLE"
    assert res.score is None


def test_benford_passes_natural_amounts_and_warns_about_fabricated_ones() -> None:
    rng = np.random.default_rng(99)
    # Natural wide-range expenditure (spans ~5+ orders of magnitude -> closely follows Benford)
    natural_exp = np.round(np.exp(rng.uniform(np.log(10), np.log(100000), size=2000)), 2)
    # Fabricated uniform digits: equal share of 1..9 leading digits -> fails Benford badly!
    lead = rng.integers(1, 10, size=2000)
    scale = 10.0 ** rng.integers(1, 5, size=2000)
    fabricated = lead * scale + rng.uniform(0.0, 0.9, size=2000) * scale

    df = pd.DataFrame({"household_expenditure": natural_exp, "fabricated_cost": fabricated})

    nat_res = benford_test(df["household_expenditure"])
    assert nat_res["mad"] < 0.012
    assert nat_res["nigrini_rating"] in ("Close Conformity", "Acceptable Conformity")

    fab_res = benford_test(df["fabricated_cost"])
    assert fab_res["mad"] > 0.030
    assert fab_res["nigrini_rating"] == "Non-Conformity"

    combined = audit_benford(df, ["household_expenditure", "fabricated_cost"])
    # First digits alone are a lead, never proof, so the check cannot fail a survey by itself.
    assert combined.status == "WARNING"
    assert combined.flagged_indices == []
    assert combined.metrics["n_tested"] == 2
    assert combined.metrics["n_nonconforming"] == 1
    assert any("chi-square over-rejects" in n for n in combined.notes)


def test_benford_probs_sum_to_one() -> None:
    assert np.sum(BENFORD_PROBS) == pytest.approx(1.0, abs=1e-12)
