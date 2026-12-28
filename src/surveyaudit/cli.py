"""Command-line interface for surveyaudit (`surveyaudit demo` and `surveyaudit run`)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from surveyaudit.auditor import SurveyAuditor, load_config_yaml, suggest_columns
from surveyaudit.benchmark import generate_demo_survey
from surveyaudit.config import SurveyConfig


def _print_summary(report) -> None:
    print(f"\n=== surveyaudit: {report.dataset_name} ({report.n_rows:,} x {report.n_cols}) ===")
    print(
        f"Overall Score: {report.overall_score:.1f} / 100 "
        f"(Grade {report.overall_grade} | {report.overall_status})\n"
    )
    for r in report.results:
        sc = f"{r.score:5.1f}" if r.score is not None else "  N/A"
        print(
            f"  [{r.status:<18}] {r.name:<22} score={sc}  "
            f"flagged={len(r.flagged_indices):<4} {r.summary}"
        )
    print()


def _export_all(report, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    html_p = report.to_html(out_dir / "audit_report.html")
    md_p = report.to_markdown(out_dir / "audit_report.md")
    json_p = report.to_json(out_dir / "audit_report.json")
    csv_p = report.to_flagged_csv(out_dir / "flagged_records.csv")
    print(f"Saved outputs to: {out_dir}")
    for p in (html_p, md_p, json_p, csv_p):
        print(f"  - {p.name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="surveyaudit",
        description="Automated statistical quality assurance & integrity audits for survey data.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run a full audit on the labeled synthetic MoSPI-style benchmark survey.",
    )
    p_demo.add_argument("--out", default="demo_report", help="Output folder for generated reports.")
    p_demo.add_argument("--rows", type=int, default=1000, help="Number of synthetic interviews.")
    p_demo.add_argument("--seed", type=int, default=42, help="Random seed.")

    p_run = sub.add_parser("run", help="Audit any survey CSV file.")
    p_run.add_argument("csv_path", help="Path to input survey CSV file.")
    p_run.add_argument("--config", default=None, help="Optional YAML SurveyConfig path.")
    p_run.add_argument("--out", default="audit_report_out", help="Output folder for reports.")
    p_run.add_argument("--name", default=None, help="Display name for the report header.")

    args = parser.parse_args(argv)

    if args.command == "demo":
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        df, cfg, _ = generate_demo_survey(n=args.rows, seed=args.seed)
        df.to_csv(out_dir / "demo_survey.csv", index=False, encoding="utf-8")
        report = SurveyAuditor(
            df, cfg, dataset_name="Synthetic MoSPI-Style Benchmark (Planted Defects)"
        ).run()
        _print_summary(report)
        _export_all(report, out_dir)
        return 0

    if args.command == "run":
        csv_path = Path(args.csv_path)
        if not csv_path.exists():
            parser.error(f"CSV file not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if args.config:
            cfg = load_config_yaml(args.config)
        else:
            hints = suggest_columns(df)
            cfg = SurveyConfig(
                id_col=hints["id_col"],
                age_col=hints["age_col"],
                weight_col=hints["weight_col"],
                strata_col=hints["strata_col"],
                psu_col=hints["psu_col"],
                enumerator_col=hints["enumerator_col"],
                duration_col=hints["duration_col"],
                outcome_col=hints["outcome_col"],
                benford_cols=hints["benford_cols"],
                battery_cols=hints["battery_cols"],
                numeric_audit_cols=hints["numeric_audit_cols"],
            )
            print("No --config provided; auto-detected column hints:", hints)

        report = SurveyAuditor(df, cfg, dataset_name=args.name or csv_path.name).run()
        _print_summary(report)
        _export_all(report, Path(args.out))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
