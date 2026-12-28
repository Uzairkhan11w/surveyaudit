"""Unit tests for Kish DEFF, effective sample size, Gini, and cluster ICC."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from surveyaudit.weights import audit_weights, cluster_icc, gini_coefficient, kish_deff


def test_equal_weights_give_deff_1_and_gini_0() -> None:
    w = np.full(200, 4.5)
    deff, n_eff = kish_deff(w)
    assert deff == pytest.approx(1.0, abs=1e-12)
    assert n_eff == pytest.approx(200.0, abs=1e-12)
    assert gini_coefficient(w) == pytest.approx(0.0, abs=1e-12)


def test_kish_deff_matches_one_plus_cv_squared() -> None:
    rng = np.random.default_rng(123)
    w = rng.lognormal(mean=0.0, sigma=0.8, size=500)
    deff, n_eff = kish_deff(w)
    cv_sq = float(np.var(w, ddof=0) / (np.mean(w) ** 2))
    assert deff == pytest.approx(1.0 + cv_sq, rel=1e-12)
    assert n_eff == pytest.approx(len(w) / deff, rel=1e-12)


def test_kish_deff_is_overflow_safe_for_huge_weights() -> None:
    w = np.array([1e160, 2e160, 3e160, 4e160])
    deff, n_eff = kish_deff(w)
    expected_deff, _ = kish_deff(np.array([1.0, 2.0, 3.0, 4.0]))
    assert np.isfinite(deff)
    assert deff == pytest.approx(expected_deff, rel=1e-12)
    assert n_eff == pytest.approx(4.0 / expected_deff, rel=1e-12)


def test_audit_weights_flags_invalid_and_detects_bad_stratum() -> None:
    w = np.concatenate([np.full(100, 1.0), np.full(49, 1.0), np.array([250.0])])
    strata = ["clean"] * 100 + ["skewed"] * 50
    df = pd.DataFrame({"w": w, "stratum": strata})
    df.loc[0, "w"] = 0.0
    df.loc[1, "w"] = -3.0
    df.loc[2, "w"] = np.nan

    res = audit_weights(df, weight_col="w", strata_col="stratum")
    assert res.metrics["zero_count"] == 1
    assert res.metrics["negative_count"] == 1
    assert res.metrics["missing_count"] == 1
    assert set(res.flagged_indices) == {0, 1, 2}
    assert res.status == "FAIL"
    table = {r["stratum"]: r for r in res.tables["stratum_weights"]}
    assert table["clean"]["deff_w"] == pytest.approx(1.0, abs=1e-6)
    assert table["skewed"]["deff_w"] > 10.0


def test_cluster_icc_high_when_clusters_differ_strongly() -> None:
    rng = np.random.default_rng(7)
    clusters = np.repeat(np.arange(20), 15)
    cluster_effects = np.repeat(rng.normal(0, 10.0, size=20), 15)
    y = cluster_effects + rng.normal(0, 1.0, size=300)
    info = cluster_icc(y, clusters)
    assert info["status"] == "OK"
    assert info["icc_clipped"] > 0.90
    assert info["deff_cluster_approx"] > 10.0


def test_audit_weights_handles_all_invalid_and_missing_column() -> None:
    df = pd.DataFrame({"w": [0.0, -1.0, np.nan]})
    res = audit_weights(df, "w")
    assert res.status == "FAIL"
    assert res.score == 0.0
    assert audit_weights(df, "missing_col").status == "SKIPPED"
