"""Reproducible real-data validation on India's MoSPI PLFS 2024 (415,549 person records).

Source:
    https://github.com/Vonter/india-plf-survey (Release `latest`: 2024.csv.zip)
License:
    Open Database License (ODbL v1.0). Raw data is NOT bundled in this repository.

Usage:
    # Download 2024.csv.zip (~30 MB) into .cache/plfs/ first, then run:
    python examples/audit_real_plfs.py
"""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import pandas as pd

from surveyaudit import LogicRule, SurveyAuditor, SurveyConfig

ZIP_PATH = Path(".cache/plfs/2024.csv.zip")
OUT_DIR = Path("demo_report")

SELECTED_COLS = [
    "Person ID",
    "State/UT",
    "District",
    "Sector",
    "FOD Sub-Region",
    "First Stage Unit (FSU)",
    "Sex",
    "Age",
    "Years of Formal Education",
    "Household Size",
    "Household Monthly Consumer Expenditure (MPCE)",
    "Household Monthly Income",
    "CWS Earnings (Salaried)",
    "CWS Earnings (Self-Employed)",
    "CWS Total Weekly Hours",
    "Person Final Weight",
]


def main() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Expected {ZIP_PATH}. Download 2024.csv.zip from "
            "https://github.com/Vonter/india-plf-survey/releases/latest first."
        )

    t0 = time.time()
    with zipfile.ZipFile(ZIP_PATH) as zf:
        csv_name = zf.namelist()[0]
        df = pd.read_csv(zf.open(csv_name), usecols=SELECTED_COLS, low_memory=False)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols in {time.time() - t0:.1f}s")

    cfg = SurveyConfig(
        id_col="Person ID",
        age_col="Age",
        weight_col="Person Final Weight",
        strata_col="State/UT",
        psu_col="First Stage Unit (FSU)",
        outcome_col="Household Monthly Consumer Expenditure (MPCE)",
        benford_cols=[
            "Household Monthly Consumer Expenditure (MPCE)",
            "CWS Earnings (Salaried)",
            "Age",
            "Household Size",
        ],
        numeric_audit_cols=[
            "Household Monthly Consumer Expenditure (MPCE)",
            "CWS Earnings (Salaried)",
            "CWS Total Weekly Hours",
            "Household Size",
        ],
        rules=[
            LogicRule(name="valid_age", column="Age", op="between", value=(0, 115)),
            LogicRule(
                name="valid_weekly_hours",
                column="CWS Total Weekly Hours",
                op="between",
                value=(0, 168),
            ),
            LogicRule(name="positive_hh_size", column="Household Size", op="ge", value=1),
        ],
    )

    t1 = time.time()
    report = SurveyAuditor(
        df, cfg, dataset_name="India MoSPI PLFS 2024 (Real Microdata, ODbL v1.0)"
    ).run()
    print(f"Audited {len(df):,} rows in {time.time() - t1:.1f}s")
    print(
        f"Overall Score: {report.overall_score:.1f}/100 "
        f"(Grade {report.overall_grade} | {report.overall_status})"
    )
    for r in report.results:
        sc = f"{r.score:5.1f}" if r.score is not None else "  N/A"
        print(
            f"  [{r.status:<18}] {r.name:<22} score={sc} "
            f"flagged={len(r.flagged_indices):<6} {r.summary}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_html(OUT_DIR / "plfs_2024_audit_report.html")
    report.to_markdown(OUT_DIR / "plfs_2024_audit_report.md")
    print(f"Saved: {OUT_DIR / 'plfs_2024_audit_report.html'}")


if __name__ == "__main__":
    main()
