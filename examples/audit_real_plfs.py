"""Audit India's Periodic Labour Force Survey 2024: 415,549 people, 101,957 households.

Source:  https://github.com/Vonter/india-plf-survey (release `latest`: 2024.csv.zip)
Licence: Open Database License (ODbL) v1.0. The microdata is NOT bundled here.

Usage:
    Put 2024.csv.zip (about 30 MB) in .cache/plfs/, then
    python examples/audit_real_plfs.py

Writes site/plfs-2024-report.html and the state-level summary in examples/plfs-2024.json.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from surveyaudit import LogicRule, SurveyAuditor, SurveyConfig
from surveyaudit.age import myers_blended_index, whipple_interval
from surveyaudit.weights import cluster_icc, kish_deff

ZIP_PATH = Path(".cache/plfs/2024.csv.zip")
SITE = Path("site")

ID, AGE, STATE = "Person ID", "Age", "State/UT"
PSU, WEIGHT = "First Stage Unit (FSU)", "Person Final Weight"
SPEND = "Household Monthly Consumer Expenditure (MPCE)"
SALARY, HOURS = "CWS Earnings (Salaried)", "CWS Total Weekly Hours"
COLUMNS = [
    ID, STATE, "Sector", PSU, "Sex", AGE, "Relationship to Head", "Marital Status",
    "Years of Formal Education", "Household Size", SPEND, SALARY,
    "CWS Earnings (Self-Employed)", HOURS, "Total Survey Time", WEIGHT,
]  # fmt: skip


def load() -> pd.DataFrame:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"{ZIP_PATH} is missing. See the top of this file.")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        df = pd.read_csv(zf.open(zf.namelist()[0]), usecols=COLUMNS, low_memory=False)
    # A person ID is the household ID plus the person's number in the household.
    df.insert(1, "Household ID", df[ID].str.rsplit(":", n=1).str[0])
    return df


def heaping(d: pd.DataFrame, all_ages: bool = True) -> dict[str, float | None]:
    ages, psu = d[AGE].to_numpy(), d[PSU].to_numpy()
    plain = whipple_interval(ages, clusters=psu)
    weighted = whipple_interval(ages, weights=d[WEIGHT].to_numpy(float), clusters=psu)
    return {
        "n": len(d),
        "whipple": round(plain["index"], 1),
        "low": round(plain["low"], 1),
        "high": round(plain["high"], 1),
        "weighted": round(weighted["index"], 1),
        # Myers' index needs every age from 10 to 89, so it is left out for adults-only groups.
        "myers": round(myers_blended_index(ages)[0], 1) if all_ages else None,
        "deff_w": round(kish_deff(d[WEIGHT].to_numpy(float))[0], 2),
    }


def main() -> None:
    t0 = time.time()
    df = load()
    print(f"Loaded {len(df):,} rows in {time.time() - t0:.1f}s")

    cfg = SurveyConfig(
        id_col=ID,
        household_col="Household ID",
        age_col=AGE,
        weight_col=WEIGHT,
        strata_col=STATE,
        psu_col=PSU,
        outcome_col=SPEND,
        benford_cols=[SPEND, SALARY, AGE, "Household Size"],
        numeric_audit_cols=[SPEND, SALARY, HOURS, "Household Size"],
        rules=[
            LogicRule(name="valid_age", column=AGE, op="between", value=(0, 115)),
            LogicRule(name="valid_weekly_hours", column=HOURS, op="between", value=(0, 168)),
            LogicRule(name="positive_household_size", column="Household Size", op="ge", value=1),
            LogicRule(
                name="child_not_married",
                column="Marital Status",
                op="eq",
                value="never married",
                when_col=AGE,
                when_op="lt",
                when_value=10,
                description="Children under 10 are recorded as never married.",
            ),
        ],
    )
    t0 = time.time()
    report = SurveyAuditor(df, cfg, dataset_name="India's labour force survey, 2024").run()
    seconds = time.time() - t0
    print(f"Audited in {seconds:.1f}s")
    for r in report.results:
        print(f"  [{r.status:<18}] {r.name:<22} {r.summary}")
        for n in r.notes:
            print(f"        - {n[:170]}")
    # The page is public, so it shows totals and never lists individual people.
    report.to_html(SITE / "plfs-2024-report.html", list_rows=False)

    counts = np.bincount(df[AGE].to_numpy(), minlength=100)[:100]
    adults = df[df[AGE].between(23, 62)]
    states = [{"state": s, **heaping(g)} for s, g in df.groupby(STATE)]
    states.sort(key=lambda r: -r["whipple"])
    per_household = cluster_icc(df[SPEND], df[PSU], units=df["Household ID"])
    out = {
        "source": "India PLFS 2024 (MoSPI), via github.com/Vonter/india-plf-survey, ODbL v1.0",
        "n_people": len(df),
        "n_households": int(df["Household ID"].nunique()),
        "n_villages_blocks": int(df[PSU].nunique()),
        "audit_seconds": round(seconds, 1),
        "age_counts": counts.tolist(),
        "india": heaping(df),
        "by_sex": {k: heaping(g) for k, g in df.groupby("Sex") if len(g) > 1000},
        "by_sector": {k: heaping(g) for k, g in df.groupby("Sector")},
        "by_schooling": {
            label: heaping(adults[adults["Years of Formal Education"].between(lo, hi)], False)
            for label, lo, hi in (
                ("no schooling", 0, 0), ("1-5 years", 1, 5), ("6-10 years", 6, 10),
                ("11-12 years", 11, 12), ("13 or more years", 13, 40),
            )
        },
        "states": states,
        "icc": per_household,
    }  # fmt: skip
    (Path(__file__).parent / "plfs-2024.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    print({k: v for k, v in out.items() if k not in ("age_counts", "states")})
    print([(s["state"], s["n"], s["whipple"], s["low"], s["high"], s["weighted"]) for s in states])


if __name__ == "__main__":
    main()
