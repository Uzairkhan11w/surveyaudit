"""Glue between the web app and the package. Runs inside the visitor's browser (Pyodide).

Every function takes and returns plain strings or bytes so the JavaScript side stays thin.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

import numpy as np
import pandas as pd

from surveyaudit.auditor import (
    AuditReport,
    SurveyAuditor,
    _sanitize_csv_cell,
    suggest_columns,
)
from surveyaudit.benchmark import (
    default_demo_rules,
    generate_careless_interviewer_survey,
    generate_clean_survey,
    generate_demo_survey,
)
from surveyaudit.config import LogicRule, SurveyConfig
from surveyaudit.explain import Mistake, explain
from surveyaudit.report import _plain, render_html, report_payload

_state: dict[str, Any] = {"df": None, "name": "", "report": None, "found": []}

# The samples are for people, so they use everyday names. The checks do not depend on names.
COLUMNS = {
    "interview_id": "Interview",
    "district": "District",
    "psu_id": "Village",
    "enumerator_id": "Interviewer",
    "duration_minutes": "Minutes taken",
    "sampling_weight": "Weight",
    "age": "Age",
    "parent_age": "Parent's age",
    "employed": "Has a job",
    "household_size": "People at home",
    "rooms": "Rooms",
    "main_income": "Main income",
    "water_source": "Water source",
    "roof_type": "Roof",
    "owns_land": "Owns land",
    "monthly_expenditure": "Monthly spending",
    "asset_value": "Value of belongings",
    "fabricated_expense": "Travel claim",
    "fixed_stipend": "Stipend",
    "likert_trust_1": "Trust in council, 1 to 5",
    "likert_trust_2": "Trust in police, 1 to 5",
    "likert_trust_3": "Trust in courts, 1 to 5",
    "likert_trust_4": "Trust in schools, 1 to 5",
    "response_status": "How it ended",
}
RULES = {
    "valid_age_range": "Nobody is younger than 0 or older than 115",
    "infant_not_employed": "A child under 5 cannot have a job",
    "child_younger_than_parent": "Nobody is older than their own parent",
}
SAMPLES = {
    "careless": ("One careless interviewer", generate_careless_interviewer_survey),
    "messy": ("A survey with many mistakes", lambda: generate_demo_survey()[:2]),
    "honest": ("An honest survey", lambda: generate_clean_survey(1000)),
}


def _everyday(df: pd.DataFrame, cfg: SurveyConfig) -> tuple[pd.DataFrame, dict[str, Any], list]:
    """Rename the columns and codes of an invented survey."""
    who = df["enumerator_id"].str.replace("ENUM_LOW", "ENUM_10")
    df = df.assign(
        enumerator_id="Interviewer " + who.str[-2:].astype(int).astype(str),
        interview_id="Home " + df["interview_id"].str[3:].astype(int).astype(str),
        psu_id=df["district"] + " " + df["psu_id"].str[-2:].astype(int).astype(str),
        response_status=df["response_status"].replace({"DK": "Don't know"}),
    ).rename(columns=COLUMNS)

    def rename(v: Any) -> Any:
        return [COLUMNS[c] for c in v] if isinstance(v, list) else COLUMNS.get(v, v)

    hints = {k: rename(getattr(cfg, k)) for k in suggest_columns(df)}
    rules = [
        vars(r)
        | {k: rename(getattr(r, k)) for k in ("column", "compare_col", "when_col")}
        | {"description": RULES[r.name]}
        for r in default_demo_rules()
    ]
    return df, hints, rules


def _read_csv(raw: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    try:
        sep = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)


def load(raw: bytes, name: str) -> str:
    """Read a CSV and describe its columns."""
    if not bytes(raw).strip():
        raise ValueError("This file is empty.")
    df = _read_csv(bytes(raw))
    if df.empty:
        raise ValueError("This file has no rows to audit.")
    df.columns = [str(c) for c in df.columns]
    return _describe(df, name, suggest_columns(df), [])


def load_sample(kind: str) -> str:
    """Load one of the invented surveys."""
    name, make = SAMPLES[kind]
    df, hints, rules = _everyday(*make())
    return _describe(df, name, hints, rules)


def _describe(df: pd.DataFrame, name: str, hints: dict[str, Any], rules: list[Any]) -> str:
    _state.update(df=df, name=name, report=None, found=[])
    columns = []
    for c in df.columns:
        values = df[c].dropna()
        columns.append(
            {
                "name": c,
                "numeric": bool(pd.api.types.is_numeric_dtype(df[c])),
                "distinct": int(values.nunique()),
                "sample": [str(v)[:40] for v in values.head(3)],
            }
        )
    out = {"name": name, "n_rows": len(df), "columns": columns, "hints": hints, "rules": rules}
    return json.dumps(_plain(out))


def run(config_json: str) -> str:
    """Audit the loaded survey and return the payload the report view draws."""
    options = json.loads(config_json)
    rules = [LogicRule(**r) for r in options.pop("rules", [])]
    cfg = SurveyConfig(**options, rules=rules)
    report = SurveyAuditor(_state["df"], cfg, dataset_name=_state["name"]).run()
    _state["report"] = report
    _state["found"] = found = explain(report)
    payload = report_payload(report, answers=True, found=found)
    payload["field"] = _field(found, cfg)
    return json.dumps(payload, allow_nan=False)


def groups(column: str) -> dict[str, Any]:
    """Number the values of one column, so the page can group rows by it."""
    codes, labels = pd.factorize(_state["df"][column].astype("string"), sort=True)
    names = [str(v)[:40] for v in labels]
    if (codes < 0).any():
        codes = np.where(codes < 0, len(names), codes)
        names.append("(blank)")
    return {"column": column, "labels": names, "codes": codes.tolist()}


def group_rows(column: str) -> str:
    return json.dumps(groups(column))


def explain_row(pos: int) -> str:
    """Explain everything wrong with one row, for a click on its block."""
    out = [m.make(int(pos)) for m in _state["found"] if m.make and int(pos) in m.rows]
    return json.dumps(_plain(out))


def _field(found: list[Mistake], cfg: SurveyConfig) -> dict[str, Any]:
    """Say which mistakes concern each row, for the 3D view. Holds no answers.

    `flags` has one number per row; bit i is set when mistake `ids[i]` concerns it. `raised[i]`
    is false for a pattern across the survey, where no single row is known to be wrong.
    """
    flags = np.zeros(len(_state["df"]), dtype=np.int64)
    for bit, m in enumerate(found):
        flags[m.positions()] |= 1 << bit
    views = []
    for title, column in (("Interviewer", cfg.enumerator_col), ("Area", cfg.strata_col)):
        if column and column not in [v["column"] for v in views]:
            views.append({"title": title, **groups(column)})
    return {
        "ids": [m.id for m in found],
        "raised": [not m.pattern for m in found],
        "flags": flags.tolist(),
        "groups": views,
    }


def _current() -> AuditReport:
    if _state["report"] is None:
        raise RuntimeError("Run the audit first.")
    return _state["report"]


def export_html() -> str:
    return render_html(_current())


def export_flagged_csv() -> str:
    """List the rows to check: where each is, what is wrong, then the row itself."""
    _current()
    df, reasons = _state["df"], {}
    for m in _state["found"]:
        for pos, why in m.rows.items():
            reasons.setdefault(pos, []).append(why)
    rows = sorted(reasons, key=lambda p: (-len(reasons[p]), p))
    out = df.iloc[rows].copy()
    out.insert(0, "What to check", ["; ".join(reasons[p]) for p in rows], allow_duplicates=True)
    out.insert(0, "Row in Excel", [p + 2 for p in rows], allow_duplicates=True)
    text = [not pd.api.types.is_numeric_dtype(t) for t in out.dtypes]
    for i, is_text in enumerate(text):
        if is_text:
            out.isetitem(i, out.iloc[:, i].map(_sanitize_csv_cell))
    return out.to_csv(index=False)
