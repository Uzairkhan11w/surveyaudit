"""End-to-end tests: planted-defect recall, clean baseline, security, non-mutation, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from surveyaudit import SurveyAuditor, SurveyConfig, generate_clean_survey, generate_demo_survey
from surveyaudit.auditor import _sanitize_csv_cell, load_config_yaml
from surveyaudit.cli import main as cli_main


def test_planted_defect_benchmark_catches_every_issue() -> None:
    df, cfg, gt = generate_demo_survey(n=1000, seed=42)
    df_orig = df.copy(deep=True)

    report = SurveyAuditor(df, cfg, dataset_name="Planted Benchmark").run()
    # Non-mutation invariant
    pd.testing.assert_frame_equal(df, df_orig)

    assert report.overall_status == "FAIL"
    assert report.overall_score < 70.0

    # 1. Age heaping + invalid ages caught
    age_res = report.get_result("age_heaping")
    assert age_res is not None and age_res.status == "FAIL"
    assert set(gt["invalid_ages"]).issubset(set(age_res.flagged_indices))

    # 2. Weight distortion + invalid weights caught
    wt_res = report.get_result("survey_weights")
    assert wt_res is not None and wt_res.status == "FAIL"
    assert set(gt["invalid_weights"]).issubset(set(wt_res.flagged_indices))

    # 3. Benford catches fabricated column AND skips age/likert/fixed_stipend!
    bf_res = report.get_result("benford_digit_test")
    assert bf_res is not None and bf_res.status == "WARNING"
    bf_map = {r["column"]: r for r in bf_res.tables["benford_columns"]}
    for bad_col in gt["benford_unsuitable_cols"]:
        assert bf_map[bad_col]["status"] == "SKIPPED_UNSUITABLE"
    for fab_col in gt["benford_nonconforming_cols"]:
        assert bf_map[fab_col]["status"] == "WARNING"
    assert bf_map["asset_value"]["status"] == "PASS"

    # 4. Every row-level defect is found row by row
    assert report.get_result("duplicates").status in ("WARNING", "FAIL")
    assert report.get_result("interview_duration").status == "FAIL"
    found_by = {
        "bad_age": "age_heaping",
        "bad_weight": "survey_weights",
        "copy": "duplicates",
        "duplicate_id": "duplicates",
        "impossible_answer": "logic_rules",
        "near_copy": "duplicates",
        "negative_duration": "interview_duration",
        "straightline": "straightlining",
    }
    for defect, check in found_by.items():
        planted = set(gt["rows"][defect])
        assert planted, defect
        assert planted <= set(report.get_result(check).flagged_indices), defect
    assert report.get_result("logic_rules").status in ("WARNING", "FAIL")

    # 5. MAR missingness detected
    miss_res = report.get_result("missingness")
    mar_map = {r["column"]: r for r in miss_res.tables["mar_predictability"]}
    assert mar_map[gt["mar_column"]]["evidence_against_mcar"]

    # 6. Rogue enumerator flagged; low-n enumerator excluded from significance tests
    en_res = report.get_result("enumerator_anomalies")
    flagged_enums = {r["enumerator"] for r in en_res.tables["enumerator_flags"]}
    assert gt["rogue_enumerator"] in flagged_enums
    assert gt["excluded_low_n_enumerator"] not in flagged_enums

    # 7. Flagged records table populated & sorted descending by flag count
    flagged = report.flagged_records()
    assert len(flagged) > 50
    assert flagged["n_flags"].is_monotonic_decreasing


def test_clean_survey_passes_with_zero_false_fails() -> None:
    df, cfg = generate_clean_survey(n=800, seed=42)
    report = SurveyAuditor(df, cfg, dataset_name="Clean Control Survey").run()
    assert report.overall_score >= 85.0
    assert report.overall_grade in ("A", "B")
    assert all(r.status != "FAIL" for r in report.results)


def test_scorecard_renormalizes_without_penalizing_skipped_checks() -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": ["a", "b", "c", "d", "e"]})
    report = SurveyAuditor(df, SurveyConfig(), dataset_name="Minimal").run()
    # Only missingness applies (0% missing -> score 100.0)
    assert report.overall_score == 100.0
    assert report.overall_grade == "A"
    assert report.overall_status == "PASS"


def test_html_escapes_xss_and_csv_sanitizes_formulas(tmp_path: Path) -> None:
    payload = "<script>alert('xss')</script>"
    df = pd.DataFrame(
        {
            "id": ["R1", "R2", "R3", "R4"],
            "note": [payload, "=CMD|' /C calc'!A0", "-99", "normal"],
        }
    )
    report = SurveyAuditor(df, SurveyConfig(id_col="id"), dataset_name=payload).run()
    html_path = report.to_html(tmp_path / "r.html")
    content = html_path.read_text(encoding="utf-8")
    assert "<script>alert('xss')</script>" not in content
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in content

    assert _sanitize_csv_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert _sanitize_csv_cell("-CMD|calc") == "'-CMD|calc"
    assert _sanitize_csv_cell("-99") == "-99"


def test_yaml_safe_loader_and_cli_demo(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
id_col: interview_id
age_col: age
weight_col: sampling_weight
whipple_age_range: [23, 62]
rules:
  - name: valid_age
    column: age
    op: between
    value: [0, 115]
""",
        encoding="utf-8",
    )
    cfg = load_config_yaml(cfg_path)
    assert cfg.age_col == "age"
    assert cfg.whipple_age_range == (23, 62)
    assert len(cfg.rules) == 1

    out_dir = tmp_path / "demo_out"
    rc = cli_main(["demo", "--out", str(out_dir), "--rows", "1000", "--seed", "42"])
    assert rc == 0
    for fname in (
        "demo_survey.csv",
        "audit_report.html",
        "audit_report.md",
        "audit_report.json",
        "flagged_records.csv",
    ):
        assert (out_dir / fname).exists(), f"Missing output file {fname}"

    parsed = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert parsed["n_rows"] == 1000
    assert len(parsed["checks"]) == 10
