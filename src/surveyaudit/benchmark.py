"""Explicitly labeled synthetic household-survey benchmarks for validation & demos.

Note:
    These datasets are 100% synthetic (no confidential or private government
    microdata is ever bundled). They model realistic official-statistics field
    structures so we can measure exact detection recall and verify zero false
    alarms on clean or non-Benford columns.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from surveyaudit.config import LogicRule, SurveyConfig


def default_demo_rules() -> list[LogicRule]:
    """Standard logical consistency rules for the synthetic benchmark."""
    return [
        LogicRule(
            name="valid_age_range",
            column="age",
            op="between",
            value=(0, 115),
            description="Respondent age must be between 0 and 115 years.",
        ),
        LogicRule(
            name="infant_not_employed",
            column="employed",
            op="eq",
            value=0,
            when_col="age",
            when_op="lt",
            when_value=5,
            description="Children under 5 cannot be marked as employed.",
        ),
        LogicRule(
            name="child_younger_than_parent",
            column="age",
            op="lt",
            compare_col="parent_age",
            description="Respondent age must be less than recorded parent_age.",
        ),
    ]


def generate_clean_survey(n: int = 800, seed: int = 42) -> tuple[pd.DataFrame, SurveyConfig]:
    """Generate a clean, defect-free synthetic household survey (sanity baseline)."""
    rng = np.random.default_rng(seed)
    districts = ["Srinagar", "Baramulla", "Anantnag", "Budgam"]
    enumerators = [f"ENUM_0{i}" for i in range(1, 7)]

    # Balanced single-year adult ages (zero artificial heaping)
    ages = np.resize(np.arange(10, 80, dtype=int), n).copy()
    rng.shuffle(ages)
    parent_age = ages + rng.integers(20, 35, size=n)

    # Wide-range natural lognormal expenditure (untruncated tails -> naturally Benford compliant)
    monthly_exp = np.round(rng.lognormal(mean=np.log(12000), sigma=1.6, size=n), 2)
    weights = np.round(rng.uniform(0.8, 1.4, size=n), 3)
    durations = np.round(np.clip(rng.normal(32.0, 5.0, size=n), 18.0, 55.0), 1)
    district = rng.choice(districts, size=n)
    psu_id = [f"{d[:3].upper()}_{rng.integers(1, 11):02d}" for d in district]
    enum_col = rng.choice(enumerators, size=n)

    # Balanced Likert battery responses (minimal straightlining)
    q1 = rng.integers(1, 6, size=n)
    q2 = (q1 % 5) + 1
    q3 = rng.integers(1, 6, size=n)
    q4 = ((q3 + 1) % 5) + 1

    df = pd.DataFrame(
        {
            "interview_id": [f"HH-{i:04d}" for i in range(1, n + 1)],
            "district": district,
            "psu_id": psu_id,
            "enumerator_id": enum_col,
            "duration_minutes": durations,
            "sampling_weight": weights,
            "age": ages,
            "parent_age": parent_age,
            "employed": (ages >= 18).astype(int) * rng.binomial(1, 0.65, size=n),
            "monthly_expenditure": monthly_exp,
            "household_size": rng.integers(1, 9, size=n),
            "fixed_stipend": np.full(n, 1500.0),
            "likert_trust_1": q1,
            "likert_trust_2": q2,
            "likert_trust_3": q3,
            "likert_trust_4": q4,
            "consent_note": rng.choice(["Complete", "Verified", "Phone OK"], size=n),
        }
    )

    config = SurveyConfig(
        id_col="interview_id",
        age_col="age",
        weight_col="sampling_weight",
        strata_col="district",
        psu_col="psu_id",
        enumerator_col="enumerator_id",
        duration_col="duration_minutes",
        outcome_col="monthly_expenditure",
        benford_cols=["monthly_expenditure", "age", "likert_trust_1", "fixed_stipend"],
        battery_cols=["likert_trust_1", "likert_trust_2", "likert_trust_3", "likert_trust_4"],
        numeric_audit_cols=["monthly_expenditure", "household_size"],
        rules=default_demo_rules(),
        min_duration_minutes=10.0,
        random_state=seed,
    )
    return df, config


def generate_demo_survey(
    n: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, SurveyConfig, dict[str, Any]]:
    """Generate a synthetic MoSPI-style survey with KNOWN planted defects.

    Labeling note: 100% synthetic data for testing, demos, and Precision/Recall checks.
    """
    rng = np.random.default_rng(seed)
    districts = ["Srinagar", "Baramulla", "Anantnag", "Budgam"]
    enumerators = [f"ENUM_0{i}" for i in range(1, 8)]  # 7 normal enumerators

    district = rng.choice(districts, size=n)
    psu_id = [f"{d[:3].upper()}_{rng.integers(1, 13):02d}" for d in district]
    enum_col = rng.choice(enumerators, size=n).astype(object)
    ages = rng.integers(10, 80, size=n).astype(object)

    # Planted defect 1: Strong age heaping onto multiples of 5 (38% of adults)
    heap_mask = rng.random(n) < 0.38
    for i in np.where(heap_mask)[0]:
        ages[i] = int(np.round(int(ages[i]) / 5.0) * 5)

    ages_num = np.array([int(a) for a in ages], dtype=float)
    parent_age = (ages_num + rng.integers(20, 35, size=n)).astype(float)
    employed = ((ages_num >= 18) & (rng.random(n) < 0.65)).astype(int)

    # Wide-range natural lognormal expenditure (Benford valid) + fabricated uniform-digit column
    monthly_exp = np.round(rng.lognormal(mean=np.log(12000), sigma=1.6, size=n), 2)
    lead = rng.integers(1, 10, size=n)
    scale = 10.0 ** rng.integers(2, 5, size=n)
    fabricated_exp = np.round(lead * scale + rng.uniform(0.0, 0.9, size=n) * scale, 2)

    # Fixed stipend + Likert (Benford guardrail traps — MUST be skipped as unsuitable!)
    fixed_stipend = np.where(rng.random(n) < 0.85, 1500.0, rng.uniform(500, 5000, size=n))
    q1 = rng.integers(1, 6, size=n)
    q2 = (q1 % 5) + 1
    q3 = rng.integers(1, 6, size=n)
    q4 = ((q3 + 1) % 5) + 1

    weights = np.round(rng.uniform(0.8, 2.5, size=n), 3)
    durations = np.round(np.clip(rng.normal(33.0, 5.5, size=n), 15.0, 60.0), 1)
    hh_size = rng.integers(1, 9, size=n)
    status_note = np.full(n, "Complete", dtype=object)

    # Planted defect 2: Rogue enumerator ENUM_08 (fast interviews + high DK rate)
    rogue_idx = np.arange(n - 66, n - 6)  # 60 rows
    enum_col[rogue_idx] = "ENUM_08"
    durations[rogue_idx] = np.round(
        np.clip(rng.normal(9.0, 2.0, size=len(rogue_idx)), 4.0, 14.0), 1
    )
    dk_hits = rogue_idx[rng.random(len(rogue_idx)) < 0.45]
    status_note[dk_hits] = "DK"

    # Low-n enumerator ENUM_LOW (6 rows -> must be excluded from hypothesis tests!)
    low_n_idx = np.arange(n - 6, n)
    enum_col[low_n_idx] = "ENUM_LOW"
    durations[low_n_idx] = 4.0

    # Planted defect 3: Weight distortion in Budgam + 2 invalid weights (0 and negative)
    budgam_idx = np.where(district == "Budgam")[0][:6]
    weights[budgam_idx] = rng.uniform(180.0, 260.0, size=len(budgam_idx))
    weights[10] = 0.0
    weights[11] = -1.5

    # Planted defect 4: Invalid ages (-4, 138, "unknown")
    ages[20] = -4
    ages[21] = 138
    ages[22] = "unknown"

    # Planted defect 5: Logic rule violations (infants marked employed + child >= parent_age)
    for idx in range(30, 38):
        ages[idx] = 3
        employed[idx] = 1
    for idx in range(40, 46):
        ages[idx] = 42
        parent_age[idx] = 35

    # Planted defect 6: Negative & unusually long durations
    durations[50] = -2.0
    durations[51] = 0.0
    durations[52:56] = [245.0, 280.0, 310.0, 360.0]

    # Planted defect 7: Straightlining across all 4 Likert items
    for idx in range(60, 85):
        q1[idx] = q2[idx] = q3[idx] = q4[idx] = 3

    # Planted defect 8: Coded sentinels + MAR missingness in monthly_expenditure
    exp_col = monthly_exp.astype(object)
    exp_col[90:100] = -99
    status_note[100:110] = "Refused"
    for i in range(120, n - 70):
        # Older respondents in Budgam skip monthly_expenditure systematically -> MAR!
        is_old_budgam = (district[i] == "Budgam") and (ages_num[i] >= 45)
        if rng.random() < (0.72 if is_old_budgam else 0.04):
            exp_col[i] = np.nan

    df = pd.DataFrame(
        {
            "interview_id": [f"HH-{i:04d}" for i in range(1, n + 1)],
            "district": district,
            "psu_id": psu_id,
            "enumerator_id": enum_col,
            "duration_minutes": durations,
            "sampling_weight": weights,
            "age": ages,
            "parent_age": parent_age,
            "employed": employed,
            "monthly_expenditure": exp_col,
            "fabricated_expense": fabricated_exp,
            "fixed_stipend": fixed_stipend,
            "household_size": hh_size,
            "likert_trust_1": q1,
            "likert_trust_2": q2,
            "likert_trust_3": q3,
            "likert_trust_4": q4,
            "response_status": status_note,
        }
    )

    # Planted defect 9: 5 exact duplicate IDs + 6 cloned response fingerprints (new IDs!)
    for src, dst in ((200, 201), (202, 203), (204, 205), (206, 207), (208, 209)):
        df.loc[dst, "interview_id"] = df.loc[src, "interview_id"]
    for src, dst in (
        (220, 221),
        (222, 223),
        (224, 225),
        (226, 227),
        (228, 229),
        (230, 231),
    ):
        for c in df.columns:
            if c not in ("interview_id", "duration_minutes", "enumerator_id", "sampling_weight"):
                df.loc[dst, c] = df.loc[src, c]

    config = SurveyConfig(
        id_col="interview_id",
        age_col="age",
        weight_col="sampling_weight",
        strata_col="district",
        psu_col="psu_id",
        enumerator_col="enumerator_id",
        duration_col="duration_minutes",
        outcome_col="monthly_expenditure",
        benford_cols=[
            "monthly_expenditure",
            "fabricated_expense",
            "age",
            "likert_trust_1",
            "fixed_stipend",
        ],
        battery_cols=["likert_trust_1", "likert_trust_2", "likert_trust_3", "likert_trust_4"],
        numeric_audit_cols=["monthly_expenditure", "fabricated_expense", "household_size"],
        rules=default_demo_rules(),
        min_duration_minutes=10.0,
        random_state=seed,
    )

    ground_truth = {
        "age_heaping": True,
        "invalid_ages": [20, 21, 22],
        "weight_distortion": True,
        "invalid_weights": [10, 11],
        "benford_unsuitable_cols": ["age", "likert_trust_1", "fixed_stipend"],
        "benford_nonconforming_cols": ["fabricated_expense"],
        "rogue_enumerator": "ENUM_08",
        "excluded_low_n_enumerator": "ENUM_LOW",
        "mar_column": "monthly_expenditure",
    }
    return df, config, ground_truth
