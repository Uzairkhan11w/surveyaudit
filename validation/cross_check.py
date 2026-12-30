"""Check surveyaudit against an independent implementation in base R.

    python validation/cross_check.py            # needs R; no extra R packages

Writes validation/cross_check.json. Exits with an error if anything disagrees.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from surveyaudit.age import myers_blended_index, whipple_index, whipple_interval
from surveyaudit.benchmark import generate_clean_survey
from surveyaudit.benford import benford_test
from surveyaudit.stats_utils import benjamini_hochberg, compare_rates, compare_values
from surveyaudit.weights import cluster_icc, kish_deff

HERE = Path(__file__).parent


def find_rscript() -> str:
    found = shutil.which("Rscript")
    if not found:
        installs = sorted(Path("C:/Program Files/R").glob("R-*/bin/Rscript.exe"))
        found = str(installs[-1]) if installs else None
    if not found:
        sys.exit("Rscript was not found. Install R, or add it to PATH.")
    return found


def main() -> None:
    df, _ = generate_clean_survey(1500, seed=7)
    df = df.dropna(subset=["monthly_expenditure", "asset_value"]).reset_index(drop=True)
    d = pd.DataFrame(
        {
            "age": df.age,
            "psu": df.psu_id,
            "district": df.district,
            "enum": df.enumerator_id,
            "weight": df.sampling_weight,
            "spend": df.monthly_expenditure,
            "asset": df.asset_value.astype("int64"),
            "minutes": df.duration_minutes,
            "employed": df.employed,
            "rare": (df.response_status != "Complete").astype(int),
        }
    )
    g = (d.enum == "ENUM_03").to_numpy()
    q = benjamini_hochberg([0.001, 0.012, 0.03, 0.04, 0.2, 0.7])
    ours = {
        "whipple": whipple_index(d.age)[0],
        "myers": myers_blended_index(d.age)[0],
        "whipple_se_clustered": whipple_interval(d.age, clusters=d.psu.to_numpy())["se"],
        "kish_deff": kish_deff(d.weight.to_numpy())[0],
        "icc": cluster_icc(d.spend, d.psu)["icc_raw"],
        "benford_chi2": benford_test(d.asset)["chi2_stat"],
        "rate_chisq_p": compare_rates(d.employed == 1, g),
        "rate_fisher_p": compare_rates(d.rare == 1, g),
        "rate_cmh_p": compare_rates(d.employed == 1, g, d.district.to_numpy()),
        "wilcoxon_p": compare_values(d.minutes, g)[0],
        "van_elteren_p": compare_values(d.minutes, g, d.district.to_numpy())[0],
        **{f"bh_q{i + 1}": v for i, v in enumerate(q)},
    }
    # Rounded outputs are compared at their printed precision; the jackknife is a different
    # estimator of the same standard error, so it only has to land close.
    tolerance = {"icc": 6e-5, "benford_chi2": 6e-4, "whipple_se_clustered": 0.3}
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "survey.csv"), Path(tmp, "r.csv")
        d.to_csv(src, index=False)
        script = HERE / "cross_check.R"
        subprocess.run([find_rscript(), str(script), str(src), str(dst)], check=True)
        theirs = {r["name"]: float(r["value"]) for r in csv.DictReader(dst.open())}

    rows, bad = [], 0
    for name, mine in ours.items():
        ok = bool(np.isclose(mine, theirs[name], rtol=0, atol=tolerance.get(name, 1e-9)))
        bad += not ok
        rows.append(
            {"statistic": name, "surveyaudit": float(mine), "R": theirs[name], "agrees": ok}
        )
        print(f"{'ok ' if ok else 'BAD'} {name:<22}{mine:>16.9f}{theirs[name]:>16.9f}")
    (HERE / "cross_check.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
