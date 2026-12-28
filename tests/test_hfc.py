"""Tests for High-Frequency Checks: duplicates, duration, straightlining, safe rules, outliers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from surveyaudit.config import LogicRule
from surveyaudit.hfc import (
    audit_duplicates,
    audit_duration,
    audit_logic_rules,
    audit_numeric_outliers,
    audit_straightlining,
)


def test_duplicates_catch_id_and_whitespace_cloned_fingerprints() -> None:
    df = pd.DataFrame(
        {
            "id": ["R1", "R2", "R3", "R4", "R2"],
            "district": ["Srinagar", "Baramulla", " srinagar ", "Anantnag", "Baramulla"],
            "income": [100.0, 200.0, 100.0, 300.0, 200.0],
            "note": [np.nan, "ok", np.nan, "ok", "ok"],
        }
    )
    res = audit_duplicates(df, id_col="id")
    assert res.metrics["duplicate_id_rows"] == 2  # rows 1 and 4
    assert res.metrics["suspected_clone_rows"] == 2  # rows 0 and 2 (different IDs, same answers)
    assert set(res.flagged_indices) == {0, 1, 2, 4}
    assert res.status in ("WARNING", "FAIL")


def test_duration_handles_constant_mad_zero_and_flags_speeders() -> None:
    df_const = pd.DataFrame({"dur": [30.0] * 40})
    res_const = audit_duration(df_const, duration_col="dur")
    assert res_const.metrics["mad_duration"] == 0.0
    assert res_const.status == "PASS"

    durs = [30.0, 32.0, 28.0, 31.0, 29.0] * 10 + [-2.0, 1.5, 250.0]
    df = pd.DataFrame({"dur": durs})
    res = audit_duration(df, duration_col="dur", min_duration_minutes=5.0)
    assert res.metrics["n_negative_or_zero"] == 1
    assert res.metrics["n_speeders"] == 1
    assert res.metrics["n_long_outliers"] == 1
    assert res.status == "FAIL"


def test_straightlining_requires_min_answered_items() -> None:
    df = pd.DataFrame(
        {
            "q1": [3, 1, 3, 2, np.nan],
            "q2": [3, 2, 3, 2, 4],
            "q3": [3, 3, 3, np.nan, 4],
            "q4": [3, 4, 3, np.nan, 4],
        }
    )
    # Row 0 (4/4 same), Row 2 (4/4 same), Row 4 (3/3 answered same); Row 3 only 2 answered
    res = audit_straightlining(df, battery_cols=["q1", "q2", "q3", "q4"])
    assert res.metrics["n_eligible"] == 4
    assert res.metrics["n_straightliners"] == 3
    assert set(res.flagged_indices) == {0, 2, 4}


def test_logic_rules_conditional_cross_column_and_no_eval() -> None:
    with pytest.raises(ValueError, match="Unsupported rule op"):
        LogicRule(name="bad", column="age", op="eval('1+1')")

    df = pd.DataFrame(
        {
            "age": [3, 4, 30, 10, np.nan],
            "employed": [1, 0, 1, 0, 1],
            "child_age": [2, 5, 35, 8, 12],
            "parent_age": [28, 30, 30, 40, 45],
        }
    )
    rules = [
        LogicRule(
            name="infant_not_employed",
            column="employed",
            op="eq",
            value=0,
            when_col="age",
            when_op="lt",
            when_value=5,
        ),
        LogicRule(
            name="child_younger_than_parent",
            column="child_age",
            op="lt",
            compare_col="parent_age",
        ),
    ]
    res = audit_logic_rules(df, rules)
    assert res.metrics["total_violations"] == 2
    assert set(res.flagged_indices) == {0, 2}


def test_numeric_outliers_reports_tukey_and_modified_z() -> None:
    rng = np.random.default_rng(1)
    vals = np.concatenate([rng.normal(100, 10, size=100), np.array([500.0, 800.0])])
    df = pd.DataFrame({"expense": vals})
    res = audit_numeric_outliers(df, ["expense"])
    assert res.tables["numeric_outliers"][0]["modified_z_outliers"] >= 2
    assert 100 in res.flagged_indices and 101 in res.flagged_indices


def test_numeric_outliers_ignores_sentinels_and_logs_skewed_data() -> None:
    # Regression test:
    # -99 sentinels must NOT disable log10 transform on clean lognormal expenditure.
    rng = np.random.default_rng(7)
    vals = rng.lognormal(mean=np.log(12000), sigma=1.5, size=500)
    vals[:10] = -99.0
    df = pd.DataFrame({"monthly_expenditure": vals})
    res = audit_numeric_outliers(df, ["monthly_expenditure"])
    row = res.tables["numeric_outliers"][0]
    assert row["scale"] == "log10"
    assert row["robust_outlier_pct"] < 2.0


def test_numeric_outliers_skips_zero_inflated_mad0_iqr0() -> None:
    # Regression test (real MoSPI PLFS 2024 salaried earnings edge case):
    # 89% zeros -> MAD == 0 and IQR == 0; Tukey fence [0, 0] must NOT flag every worker as outlier!
    vals = np.concatenate([np.zeros(890), np.linspace(5000, 80000, 110)])
    df = pd.DataFrame({"cws_earnings_salaried": vals})
    res = audit_numeric_outliers(df, ["cws_earnings_salaried"])
    assert res.tables["numeric_outliers"][0]["robust_outlier_pct"] == 0.0
    assert len(res.flagged_indices) == 0
    assert any("MAD=0 and IQR=0" in n for n in res.notes)
