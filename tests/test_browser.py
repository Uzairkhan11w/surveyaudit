"""The functions the web app calls."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from surveyaudit import browser
from surveyaudit.auditor import suggest_columns

ROWS = "\n".join(
    f"H{i:03d};{20 + i % 45};{'Ünal' if i % 2 else 'Zoë'};{30 + i % 9}" for i in range(120)
)
CSV = "hh_id;age;enumerator;duration_minutes\n" + ROWS


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_load_reads_other_separators_and_encodings(encoding: str) -> None:
    info = json.loads(browser.load(CSV.encode(encoding), "field"))
    assert info["n_rows"] == 120
    assert [c["name"] for c in info["columns"]] == [
        "hh_id",
        "age",
        "enumerator",
        "duration_minutes",
    ]
    assert info["columns"][2]["sample"][1] == "Ünal"
    assert info["hints"]["age_col"] == "age"
    assert info["hints"]["enumerator_col"] == "enumerator"


@pytest.mark.parametrize("raw", [b"", b"  \n ", b"a,b\n"])
def test_load_explains_files_without_rows(raw: bytes) -> None:
    with pytest.raises(ValueError, match="empty|no rows"):
        browser.load(raw, "nothing")


def test_run_applies_visitor_choices_and_never_returns_answers() -> None:
    secret = "my neighbour is ill"
    raw = f"id,age,note\n1,30,{secret}\n2,-5,ok\n3,41,ok\n".encode()
    browser.load(raw, "tiny")
    rule = {"name": "r1", "column": "age", "op": "ge", "value": 0, "description": "age >= 0"}
    text = browser.run(json.dumps({"id_col": "id", "rules": [rule]}))
    payload = json.loads(text)
    checks = {c["name"]: c for c in payload["checks"]}
    assert checks["logic_rules"]["metrics"]["total_violations"] == 1
    assert payload["flagged_rows"][0]["id"] == 2
    assert secret not in text
    assert secret not in browser.export_html()


def test_sample_runs_end_to_end() -> None:
    info = json.loads(browser.load_sample("messy"))
    payload = json.loads(browser.run(json.dumps({**info["hints"], "rules": info["rules"]})))
    assert payload["overall_status"] == "FAIL"
    assert browser.export_html().startswith("<!doctype html>")
    assert "Interviewer 9" in browser.export_flagged_csv()


def _checked(kind: str) -> dict:
    info = json.loads(browser.load_sample(kind))
    return json.loads(browser.run(json.dumps({**info["hints"], "rules": info["rules"]})))


def test_field_list_and_download_agree() -> None:
    payload = _checked("messy")
    field = payload["field"]
    raised = sum(1 << i for i, on in enumerate(field["raised"]) if on)
    n = payload["n_rows_to_check"]
    assert len(field["flags"]) == payload["n_rows"] == 1000
    assert sum((f & raised) > 0 for f in field["flags"]) == n == len(payload["flagged_rows"])
    titles = {m["id"]: m["title"] for m in payload["mistakes"]}
    for row in payload["flagged_rows"]:
        flag = field["flags"][row["row"] - 2]  # a spreadsheet counts the headings as row 1
        named = {titles[c] for i, c in enumerate(field["ids"]) if (flag & raised) >> i & 1}
        assert named == set(row["reasons"])
    saved = pd.read_csv(io.StringIO(browser.export_flagged_csv()))
    assert set(saved["Row in Excel"]) == {r["row"] for r in payload["flagged_rows"]}
    who = field["groups"][0]
    assert who["codes"].count(who["labels"].index("Interviewer 9")) == 60


def test_honest_sample_raises_nothing_and_careless_sample_names_one() -> None:
    honest = _checked("honest")
    assert honest["overall_status"] == "PASS"
    assert honest["mistakes"] == [] and honest["n_rows_to_check"] == 0
    careless = _checked("careless")
    assert [m["id"] for m in careless["mistakes"]] == ["interviewer", "copies", "rushed"]
    assert careless["mistakes"][0]["examples"][0]["title"].startswith("Interviewer 9 ")


def test_groups_give_blank_answers_their_own_group() -> None:
    browser.load(b"id,who\n1,b\n2,\n3,a\n4,b\n", "tiny")
    assert json.loads(browser.group_rows("who")) == {
        "column": "who",
        "labels": ["a", "b", "(blank)"],
        "codes": [1, 2, 0, 1],
    }


def test_column_guesses_skip_codes_and_find_rating_blocks() -> None:
    n = 60
    df = pd.DataFrame(
        {
            "respondent_id": range(n),
            "District": ["A", "B"] * (n // 2),
            "First Stage Unit (FSU)": range(5000, 5000 + n),
            "Household Weight": [1.0 + i / 100 for i in range(n)],
            "pin_code": range(190001, 190001 + n),
            "Q1": [1 + i % 5 for i in range(n)],
            "Q2": [1 + i % 4 for i in range(n)],
            "Q3": [1 + (i * 3) % 5 for i in range(n)],
            "acres_1": [i * 1.5 for i in range(n)],
        }
    )
    hints = suggest_columns(df)
    assert hints["battery_cols"] == ["Q1", "Q2", "Q3"]
    assert hints["psu_col"] == "First Stage Unit (FSU)"
    assert hints["numeric_audit_cols"] == ["acres_1"]
