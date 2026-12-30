"""Measure the auditor: how often it cries wolf, and how much it catches.

    python validation/measure.py            # about a minute on 8 cores
    python validation/measure.py --old DIR  # also score another copy of the package in DIR

False alarms: the share of honest surveys (nothing planted) on which each check raises
WARNING or FAIL. Detection: the share of surveys with exactly one planted defect on which
the matching check raises an alarm, plus row-level recall and precision.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

SIZES = (200, 500, 1000, 3000)
# defect -> (check that should notice, [(label, rows touched at n=1000, size), ...])
DEFECTS = {
    "age_heaping": (
        "age_heaping",
        [(f"{int(s * 100)}% round their age", None, s) for s in (0.05, 0.1, 0.2)],
    ),
    "rogue_interviewer": (
        "enumerator_anomalies",
        [("25 interviews", 25, 1), ("60 interviews", 60, 1)],
    ),
    "copy": ("duplicates", [("5 copies", 10, 1)]),
    "near_copy": ("duplicates", [("5 edited copies", 10, 1)]),
    "duplicate_id": ("duplicates", [("5 repeated IDs", 10, 1)]),
    "rushed": ("interview_duration", [("2% of interviews", 20, 1)]),
    "straightline": (
        "straightlining",
        [("5% of interviews", 50, 1), ("10% of interviews", 100, 1)],
    ),
    "impossible_answer": ("logic_rules", [("1% of interviews", 10, 1)]),
    "hidden_code": ("missingness", [("5 cells", 5, 1)]),
    "selective_refusal": ("missingness", [("older people refuse", None, 1)]),
    "huge_weight": ("survey_weights", [("5 weights 50x normal", 5, 1)]),
}


_OLD: dict = {}


def _old_package(folder: str) -> dict:
    """Import a second copy of the package beside the current one (once per worker)."""
    if not _OLD:
        import surveyaudit.benchmark  # noqa: F401  (load the current one first)

        current = {m: sys.modules.pop(m) for m in list(sys.modules) if m.startswith("surveyaudit")}
        sys.path.insert(0, folder)
        from surveyaudit.auditor import SurveyAuditor
        from surveyaudit.config import LogicRule, SurveyConfig

        _OLD.update(auditor=SurveyAuditor, rule=LogicRule, config=SurveyConfig)
        sys.path.remove(folder)
        for m in [m for m in sys.modules if m.startswith("surveyaudit")]:
            del sys.modules[m]
        sys.modules.update(current)
    return _OLD


def honest(args: tuple[int, int, str | None]) -> tuple[int, dict[str, str]]:
    n, seed, old = args
    from surveyaudit.auditor import SurveyAuditor
    from surveyaudit.benchmark import generate_clean_survey

    df, cfg = generate_clean_survey(n, seed)
    if old:
        pkg = _old_package(old)
        SurveyAuditor = pkg["auditor"]
        fields = {k: v for k, v in vars(cfg).items() if k in pkg["config"].__dataclass_fields__}
        fields["rules"] = [pkg["rule"](**vars(r)) for r in cfg.rules]
        cfg = pkg["config"](**fields)
    return n, {r.name: r.status for r in SurveyAuditor(df, cfg).run().results}


def planted(args) -> tuple[str, str, bool, float, float]:
    defect, label, rows, size, seed = args
    import numpy as np

    from surveyaudit.auditor import SurveyAuditor
    from surveyaudit.benchmark import generate_clean_survey, plant

    df, cfg = generate_clean_survey(1000, 10_000 + seed)
    rng = np.random.default_rng(seed)
    where = np.arange(1000) if rows is None else rng.permutation(1000)[:rows]
    truth = set(plant(df, defect, rng, where, size).tolist())
    check = DEFECTS[defect][0]
    res = SurveyAuditor(df, cfg).run(only={check}).get_result(check)
    found = set(res.flagged_indices)
    hit = len(found & truth)
    return (
        defect,
        label,
        res.status in ("WARNING", "FAIL"),
        hit / len(truth) if truth else float("nan"),
        hit / len(found) if found else float("nan"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--old", default=None)
    ap.add_argument("--out", default="validation/results.json")
    a = ap.parse_args()
    import numpy as np

    out: dict = {"reps": a.reps, "false_alarms": {}, "detection": []}
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        for tag, old in [("now", None)] + (
            [("other", str(Path(a.old).resolve()))] if a.old else []
        ):
            jobs = [(n, s, old) for n in SIZES for s in range(a.reps // (2 if old else 1))]
            table: dict = {}
            for n, statuses in pool.map(honest, jobs, chunksize=10):
                for check, st in statuses.items():
                    table.setdefault(check, {}).setdefault(str(n), []).append(
                        st in ("WARNING", "FAIL")
                    )
                table.setdefault("any_check", {}).setdefault(str(n), []).append(
                    any(st in ("WARNING", "FAIL") for st in statuses.values())
                )
            out["false_alarms"][tag] = {
                c: {n: round(float(np.mean(v)), 3) for n, v in by.items()}
                for c, by in table.items()
            }
        jobs = [
            (d, lab, rows, size, s)
            for d, (_, doses) in DEFECTS.items()
            for lab, rows, size in doses
            for s in range(max(20, a.reps * 3 // 10))
        ]
        found: dict = {}
        for d, lab, alarm, rec, prec in pool.map(planted, jobs, chunksize=10):
            found.setdefault((d, lab), []).append((alarm, rec, prec))
    row_level = {
        "rogue_interviewer",
        "copy",
        "near_copy",
        "duplicate_id",
        "rushed",
        "straightline",
        "impossible_answer",
    }
    for (d, lab), rows in found.items():
        arr = np.array(rows, dtype=float)
        item = {
            "defect": d,
            "dose": lab,
            "check": DEFECTS[d][0],
            "alarm_rate": round(arr[:, 0].mean(), 3),
        }
        if d in row_level:
            item["row_recall"] = round(float(np.nanmean(arr[:, 1])), 3)
            item["row_precision"] = round(float(np.nanmean(arr[:, 2])), 3)
        out["detection"].append(item)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for tag, table in out["false_alarms"].items():
        n_each = a.reps // (2 if tag == "other" else 1)
        print(f"\nFalse alarms on honest surveys ({tag}), {n_each} surveys per size")
        print(f"{'check':<24}" + "".join(f"{'n=' + str(n):>9}" for n in SIZES))
        for c, by in table.items():
            print(f"{c:<24}" + "".join(f"{by.get(str(n), float('nan')):>9.1%}" for n in SIZES))
    print("\nDetection with one planted defect, n=1000")
    for r in out["detection"]:
        extra = (
            f" recall={r['row_recall']:.0%} precision={r['row_precision']:.0%}"
            if "row_recall" in r
            else ""
        )
        print(f"{r['defect']:<20}{r['dose']:<26}{r['alarm_rate']:>6.0%}{extra}")


if __name__ == "__main__":
    main()
