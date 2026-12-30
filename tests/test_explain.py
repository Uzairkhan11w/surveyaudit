"""The plain-words explanations must point at the right rows and say true things."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from surveyaudit import LogicRule, SurveyAuditor, SurveyConfig, generate_demo_survey
from surveyaudit.explain import explain
from surveyaudit.report import render_html, report_payload


@pytest.fixture(scope="module")
def demo():
    df, cfg, truth = generate_demo_survey()
    report = SurveyAuditor(df, cfg).run()
    return df, report, truth["rows"], {m.id: m for m in explain(report)}


def test_planted_mistakes_are_listed_under_the_right_name(demo) -> None:
    _, _, planted, found = demo
    for defect, kind in (
        ("rogue_interviewer", "interviewer"),
        ("copy", "copies"),
        ("near_copy", "copies"),
        ("duplicate_id", "copies"),
        ("impossible_answer", "impossible"),
        ("bad_age", "impossible"),
        ("rogue_interviewer", "rushed"),
        ("negative_duration", "rushed"),
        ("hidden_code", "codes"),
        ("huge_weight", "weights"),
        ("bad_weight", "weights"),
        ("straightline", "same"),
    ):
        listed, wanted = set(found[kind].rows), set(planted[defect])
        assert len(wanted & listed) / len(wanted) >= 0.95, (defect, kind)
    assert {"rounding", "skipped", "digits"} <= set(found)


def test_copies_are_shown_beside_their_real_partner(demo) -> None:
    df, _, planted, found = demo
    half = len(planted["copy"]) // 2
    assert half
    for pos in planted["copy"]:
        example = found["copies"].make(pos)
        a, b = example["rows"]
        assert pos in (a, b)
        assert example["title"] == "These two interviews are the same"
        for col in ("age", "parent_age", "asset_value"):
            assert df[col].iloc[a] == df[col].iloc[b] or pd.isna(df[col].iloc[a])
        for q in example["form"]["fields"]:
            assert q["values"][0] == q["values"][1]


def test_examples_quote_the_row_they_point_to(demo) -> None:
    df, _, planted, found = demo
    for pos in planted["impossible_answer"]:
        example = found["impossible"].make(pos)
        shown = {q["name"]: q["values"][0] for q in example["form"]["fields"]}
        assert shown == {
            "age": str(df["age"].iloc[pos]),
            "parent_age": str(df["parent_age"].iloc[pos]),
        }
        assert example["where"][0] == ["Row in Excel", str(pos + 2)]
    assert found["codes"].make(planted["hidden_code"][0])["form"]["fields"][0]["values"] == ["-99"]


def test_rounding_estimate_is_close_to_what_was_planted(demo) -> None:
    say = demo[3]["rounding"].overall[0]["say"]  # 38% of people were made to round
    assert 33 <= int(say.split("Roughly ")[1].split(" in")[0]) <= 43


def test_shared_reports_hold_no_answers() -> None:
    df = pd.DataFrame({"id": range(1, 41), "age": [30] * 39 + [7], "job": ["none"] * 39 + ["spy"]})
    rule = LogicRule("r", "job", "eq", "none", when_col="age", when_op="lt", when_value=10)
    report = SurveyAuditor(df, SurveyConfig(id_col="id", rules=[rule])).run()
    assert "spy" in json.dumps(report_payload(report, answers=True))
    assert "spy" not in json.dumps(report_payload(report))
    page = render_html(report)
    assert "spy" not in page and '"row": 41' in page
    assert '"row": 41' not in render_html(report, list_rows=False)


def test_household_rosters_and_odd_indexes() -> None:
    df, cfg, _ = generate_demo_survey(400, 3)
    df.index = [f"r{i}" for i in range(len(df))]
    report = SurveyAuditor(df, cfg).run()
    row = report_payload(report)["flagged_rows"][0]["row"]
    assert row in df.index  # without a plain numbering, the reader gets the label they know
