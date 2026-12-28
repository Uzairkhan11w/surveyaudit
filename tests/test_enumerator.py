"""Tests for BH-FDR, enumerator anomalies, min-n guardrail, and stratum confounding."""

from __future__ import annotations

import numpy as np
import pandas as pd

from surveyaudit.enumerator import audit_enumerators
from surveyaudit.stats_utils import benjamini_hochberg, robust_modified_z


def test_benjamini_hochberg_hand_computed() -> None:
    p = [0.01, 0.04, 0.03, 0.20]
    # Sorted: 0.01 (r=1 -> 0.04), 0.03 (r=2 -> 0.06), 0.04 (r=3 -> 0.0533), 0.20 (r=4 -> 0.20)
    # Backward cumulative min: [0.04, 0.05333, 0.05333, 0.20]
    q = benjamini_hochberg(p)
    np.testing.assert_allclose(q, [0.04, 0.05333333, 0.05333333, 0.20], atol=1e-6)


def test_robust_modified_z_handles_zero_mad() -> None:
    mz, mad = robust_modified_z(np.full(20, 5.0))
    assert mad == 0.0
    np.testing.assert_array_equal(mz, np.zeros(20))


def test_enumerator_flags_rogue_speeder_and_skips_low_n() -> None:
    rng = np.random.default_rng(10)
    rows = []
    # 4 honest enumerators
    for e in ("E1", "E2", "E3", "E4"):
        for _ in range(50):
            rows.append(
                {
                    "id": len(rows),
                    "enum": e,
                    "duration": float(np.clip(rng.normal(35, 5), 15, 70)),
                    "outcome": float(rng.normal(100, 15)),
                    "ans": "Yes" if rng.random() > 0.05 else "DK",
                }
            )
    # 1 rogue enumerator: super fast + high DK rate
    for _ in range(50):
        rows.append(
            {
                "id": len(rows),
                "enum": "E_ROGUE",
                "duration": float(np.clip(rng.normal(8, 2), 3, 15)),
                "outcome": float(rng.normal(100, 15)),
                "ans": "DK" if rng.random() < 0.45 else "Yes",
            }
        )
    # 1 low-n enumerator (should be excluded from tests)
    for _ in range(5):
        rows.append(
            {"id": len(rows), "enum": "E_TINY", "duration": 2.0, "outcome": 500.0, "ans": "DK"}
        )

    df = pd.DataFrame(rows)
    res = audit_enumerators(
        df,
        enumerator_col="enum",
        id_col="id",
        duration_col="duration",
        outcome_col="outcome",
        min_enumerator_n=15,
    )
    assert res.metrics["n_enumerators_eligible"] == 5
    assert res.metrics["n_low_n_excluded"] == 1
    flagged = {r["enumerator"] for r in res.tables["enumerator_flags"]}
    assert "E_ROGUE" in flagged
    assert "E_TINY" not in flagged
    assert any("NOT proof of fraud" in n for n in res.notes)


def test_enumerator_recognizes_stratum_confounding() -> None:
    rng = np.random.default_rng(21)
    rows = []
    # Wealthy district D_HIGH has outcome ~500; Poor district D_LOW has outcome ~100.
    # E_HIGH works ONLY in D_HIGH alongside peer E_HIGH2 -> global diff disappears within stratum!
    for e, dist, mu in (
        ("E_LOW1", "D_LOW", 100.0),
        ("E_LOW2", "D_LOW", 100.0),
        ("E_HIGH1", "D_HIGH", 500.0),
        ("E_HIGH2", "D_HIGH", 500.0),
    ):
        for _ in range(40):
            rows.append(
                {
                    "id": len(rows),
                    "enum": e,
                    "stratum": dist,
                    "outcome": float(rng.normal(mu, 15.0)),
                }
            )
    df = pd.DataFrame(rows)
    res = audit_enumerators(
        df, enumerator_col="enum", id_col="id", strata_col="stratum", outcome_col="outcome"
    )
    assert res.metrics["n_flagged_enumerators"] == 0
    assert any("district/area confounding" in n for n in res.notes)


def test_enumerator_skips_when_fewer_than_two_eligible() -> None:
    df = pd.DataFrame({"enum": ["E1"] * 30 + ["E2"] * 3})
    res = audit_enumerators(df, enumerator_col="enum", min_enumerator_n=15)
    assert res.status == "SKIPPED"
    assert res.score is None
