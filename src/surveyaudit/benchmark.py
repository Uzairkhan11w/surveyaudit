"""Synthetic household surveys with known truth, for measuring the auditor itself.

Everything here is invented; no government microdata is bundled.

`generate_clean_survey` is honest fieldwork, not idealised fieldwork. Ages are random
draws, villages differ in wealth, interviewers differ a little in pace, a few people
refuse a question, and some give the same rating to every item because they mean it.
Any alarm raised on it is a false alarm.

`generate_demo_survey` plants defects in such a survey and records every affected row.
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


DISTRICTS = ("Srinagar", "Baramulla", "Anantnag", "Budgam")
BATTERY = ["likert_trust_1", "likert_trust_2", "likert_trust_3", "likert_trust_4"]


def _honest_survey(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate n honest interviews: 4 districts, 12 villages each, 8 interviewers."""
    d = rng.choice(4, size=n, p=[0.32, 0.26, 0.24, 0.18])
    village = rng.integers(0, 12, size=n)
    wealth = np.array([0.15, 0.0, -0.05, -0.20])[d] + rng.normal(0, 0.22, (4, 12))[d, village]

    # Each district has a team of four; two of them share each village.
    team = np.array([[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7], [6, 7, 0, 1]])
    slot = (village + rng.integers(0, 2, size=n)) % 4
    enum = team[d, slot]
    pace = rng.normal(0, 0.06, size=8)[enum]

    # Single years 10-84, declining with age as a real population does. No digit preference.
    p_age = np.linspace(1.6, 0.25, 75)
    ages = rng.choice(np.arange(10, 85), size=n, p=p_age / p_age.sum())
    hh_size = 1 + rng.poisson(3.6, size=n)
    mood = rng.normal(0, 1, size=n)

    def rating() -> np.ndarray:
        score = 0.55 * mood + 0.835 * rng.normal(0, 1, size=n)
        return np.digitize(score, [-1.3, -0.45, 0.4, 1.25]) + 1

    spend = rng.lognormal(np.log(14000) + wealth + 0.09 * (hh_size - 4.6), 0.5)
    adult = (ages >= 18) & (ages <= 66)
    df = pd.DataFrame(
        {
            "interview_id": [f"HH-{i:05d}" for i in range(1, n + 1)],
            "district": np.array(DISTRICTS)[d],
            "psu_id": [f"{DISTRICTS[a][:3].upper()}_{b + 1:02d}" for a, b in zip(d, village)],
            "enumerator_id": [f"ENUM_{e + 1:02d}" for e in enum],
            "duration_minutes": np.round(32 * np.exp(pace + rng.normal(0, 0.22, size=n)), 1),
            "sampling_weight": np.round(np.exp(rng.normal(0, 0.35, size=n)), 3),
            "age": ages,
            "parent_age": ages + np.clip(np.round(rng.normal(27, 5.5, size=n)), 16, 45).astype(int),
            "employed": (adult & (rng.random(n) < 0.58)).astype(int),
            "household_size": hh_size,
            "rooms": np.clip(rng.poisson(2.2 + 0.25 * hh_size), 1, 12),
            "main_income": rng.choice(
                ["farming", "wages", "salary", "business", "pension"],
                n,
                p=[0.3, 0.27, 0.2, 0.15, 0.08],
            ),
            "water_source": rng.choice(
                ["piped", "tube well", "spring", "tanker"], n, p=[0.6, 0.2, 0.13, 0.07]
            ),
            "roof_type": rng.choice(
                ["metal sheet", "concrete", "wood or mud"], n, p=[0.68, 0.24, 0.08]
            ),
            "owns_land": np.where(rng.random(n) < 0.55, "yes", "no"),
            "monthly_expenditure": np.round(spend, -1),
            "asset_value": np.round(rng.lognormal(np.log(90000) + wealth, 1.7), 0) + 1,
            "fixed_stipend": np.where(
                rng.random(n) < 0.85, 1500.0, np.round(rng.uniform(500, 5000, n))
            ),
            **{q: rating() for q in BATTERY},
            "response_status": rng.choice(
                ["Complete", "DK", "Refused"], n, p=[0.985, 0.008, 0.007]
            ),
        }
    )
    df["monthly_expenditure"] = df["monthly_expenditure"].mask(rng.random(n) < 0.02)
    df["asset_value"] = df["asset_value"].mask(rng.random(n) < 0.03)
    # The default integer is 32 bits on Windows and in browsers; use one width everywhere.
    whole = [c for c in df.columns if pd.api.types.is_integer_dtype(df[c])]
    return df.astype({c: "int64" for c in whole})


def _survey_config(benford_cols: list[str], numeric_cols: list[str], seed: int) -> SurveyConfig:
    return SurveyConfig(
        id_col="interview_id",
        age_col="age",
        weight_col="sampling_weight",
        strata_col="district",
        psu_col="psu_id",
        enumerator_col="enumerator_id",
        duration_col="duration_minutes",
        outcome_col="monthly_expenditure",
        benford_cols=benford_cols,
        battery_cols=list(BATTERY),
        numeric_audit_cols=numeric_cols,
        rules=default_demo_rules(),
        min_duration_minutes=10.0,
        random_state=seed,
    )


def generate_clean_survey(n: int = 800, seed: int = 42) -> tuple[pd.DataFrame, SurveyConfig]:
    """Return an honest survey with no planted defects, and a matching config."""
    df = _honest_survey(n, np.random.default_rng(seed))
    cfg = _survey_config(
        ["asset_value", "monthly_expenditure", "age", "likert_trust_1", "fixed_stipend"],
        ["monthly_expenditure", "asset_value", "household_size"],
        seed,
    )
    return df, cfg


def plant(
    df: pd.DataFrame, defect: str, rng: np.random.Generator, rows: np.ndarray, size: float = 1.0
) -> np.ndarray:
    """Plant one kind of defect in `df` (in place) and return the affected index labels.

    `size` scales how severe the defect is where that makes sense: the share of people
    rounding their age, or how fast a rushed interview is.
    """
    n = len(rows)
    if defect == "age_heaping":
        hit = rows[rng.random(n) < size]
        ages = pd.to_numeric(df.loc[hit, "age"]).to_numpy()
        df.loc[hit, "age"] = (np.round(ages / 5) * 5).astype(int)
        return hit
    if defect == "bad_age":
        df["age"] = df["age"].astype(object)
        df.loc[rows, "age"] = np.resize(np.array([-4, 138, "unknown"], dtype=object), n)
    elif defect == "bad_weight":
        df.loc[rows, "sampling_weight"] = np.resize([0.0, -1.5], n)
    elif defect == "huge_weight":
        df.loc[rows, "sampling_weight"] = np.round(rng.uniform(40, 60, n), 3)
    elif defect == "impossible_answer":
        ages = pd.to_numeric(df.loc[rows, "age"]).to_numpy(dtype=df["parent_age"].dtype)
        df.loc[rows, "parent_age"] = ages - rng.integers(1, 9, n).astype(ages.dtype)
    elif defect == "rushed":
        df.loc[rows, "duration_minutes"] = np.round(np.clip(rng.normal(8, 1.0, n), 4, 9.8), 1)
    elif defect == "negative_duration":
        df.loc[rows, "duration_minutes"] = np.resize([-2.0, 0.0], n)
    elif defect == "straightline":
        answer = rng.integers(1, 6, n)
        for q in BATTERY:
            df.loc[rows, q] = answer
    elif defect == "hidden_code":
        df.loc[rows, "monthly_expenditure"] = -99
    elif defect in ("duplicate_id", "copy", "near_copy"):
        src, dst = rows[: n // 2], rows[n // 2 : 2 * (n // 2)]
        if defect == "duplicate_id":
            df.loc[dst, "interview_id"] = df.loc[src, "interview_id"].to_numpy()
        else:
            keep = ("interview_id", "enumerator_id", "duration_minutes", "sampling_weight")
            cols = [c for c in df.columns if c not in keep]
            df.loc[dst, cols] = df.loc[src, cols].to_numpy()
            if defect == "near_copy":  # the copier edits one or two answers
                df.loc[dst, "household_size"] = df.loc[dst, "household_size"].astype(int) + 1
                half = dst[: len(dst) // 2]
                df.loc[half, "likert_trust_2"] = df.loc[half, "likert_trust_2"].astype(int) % 5 + 1
    elif defect == "rogue_interviewer":
        df.loc[rows, "enumerator_id"] = "ENUM_09"
        df.loc[rows, "duration_minutes"] = np.round(np.clip(rng.normal(9, 2, n), 4, 14), 1)
        df.loc[rows[rng.random(n) < 0.45], "response_status"] = "DK"
    elif defect == "selective_refusal":
        chance = np.where(pd.to_numeric(df.loc[rows, "age"], errors="coerce") >= 45, 0.60, 0.03)
        hit = rows[rng.random(n) < chance]
        df.loc[hit, "monthly_expenditure"] = np.nan
        return hit
    else:
        raise ValueError(f"Unknown defect {defect!r}")
    return rows


def generate_careless_interviewer_survey(
    n: int = 700, seed: int = 3
) -> tuple[pd.DataFrame, SurveyConfig]:
    """Return an honest survey in which one interviewer rushed, skipped and copied."""
    rng = np.random.default_rng(seed)
    df, cfg = generate_clean_survey(n, seed)
    rows = np.sort(rng.choice(n, 64, replace=False))
    plant(df, "rogue_interviewer", rng, rows)
    plant(df, "copy", rng, rng.permutation(rows)[:24])
    return df, cfg


def generate_demo_survey(
    n: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, SurveyConfig, dict[str, Any]]:
    """Return a synthetic survey with planted defects, its config, and the ground truth.

    `ground_truth["rows"]` maps each planted defect to the index labels it touched.
    """
    if n < 400:
        raise ValueError("The demo survey needs n >= 400 to hold every planted defect.")
    rng = np.random.default_rng(seed)
    df = _honest_survey(n, rng)

    # Invented travel claims: the first digit is picked evenly from 1 to 9, as people do.
    scale = 10.0 ** rng.integers(2, 5, size=n)
    claims = np.round((rng.integers(1, 10, size=n) + rng.uniform(0, 0.9, size=n)) * scale, 0)
    df.insert(df.columns.get_loc("fixed_stipend"), "fabricated_expense", claims)

    rows: dict[str, np.ndarray] = {}
    rows["age_heaping"] = plant(df, "age_heaping", rng, np.arange(n), 0.38)
    rows["selective_refusal"] = plant(df, "selective_refusal", rng, np.arange(n - 70))
    deck = rng.permutation(n - 70)  # every other defect gets its own rows
    start = 0
    for defect, count in (
        ("bad_age", 3),
        ("bad_weight", 2),
        ("huge_weight", 6),
        ("impossible_answer", 14),
        ("negative_duration", 2),
        ("straightline", 40),
        ("hidden_code", 10),
        ("duplicate_id", 10),
        ("copy", 12),
        ("near_copy", 16),
    ):
        rows[defect] = plant(df, defect, rng, deck[start : start + count])
        start += count
    rows["rogue_interviewer"] = plant(df, "rogue_interviewer", rng, np.arange(n - 66, n - 6))
    df.loc[n - 6 :, "enumerator_id"] = "ENUM_LOW"  # too few interviews to judge

    cfg = _survey_config(
        ["asset_value", "fabricated_expense", "age", "likert_trust_1", "fixed_stipend"],
        ["monthly_expenditure", "asset_value", "household_size"],
        seed,
    )
    truth = {
        "rows": {k: [int(i) for i in np.sort(v)] for k, v in rows.items()},
        "invalid_ages": [int(i) for i in rows["bad_age"]],
        "invalid_weights": [int(i) for i in rows["bad_weight"]],
        "benford_unsuitable_cols": ["age", "likert_trust_1", "fixed_stipend"],
        "benford_nonconforming_cols": ["fabricated_expense"],
        "rogue_enumerator": "ENUM_09",
        "excluded_low_n_enumerator": "ENUM_LOW",
        "mar_column": "monthly_expenditure",
    }
    return df, cfg, truth
