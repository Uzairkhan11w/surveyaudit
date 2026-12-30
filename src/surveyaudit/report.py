"""Exporters: a self-contained interactive HTML report, Markdown, and JSON.

The HTML report and the web app draw from the same `web/report.js` and `web/report.css`,
so a downloaded report looks exactly like the page it came from. Both files are written
into the report, which therefore opens offline.

Security: respondent text reaches the page only as JSON data with "<" escaped, and the
script inserts it with `textContent`, so markup typed into a survey is shown, never run.
"""

from __future__ import annotations

import html
import json
import math
from importlib.resources import files
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from surveyaudit.explain import as_dicts, explain

if TYPE_CHECKING:
    from surveyaudit.auditor import AuditReport

STATUS_WORDS = {
    "FAIL": "Problem",
    "WARNING": "Check",
    "PASS": "Fine",
    "SKIPPED": "Not run",
    "SKIPPED_UNSUITABLE": "Not run",
}


def _plain(value: Any) -> Any:
    """Convert numpy scalars and non-finite numbers into strict JSON values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def render_json(report: AuditReport) -> str:
    """Serialize the full report to strict JSON (no NaN or Infinity)."""
    return json.dumps(_plain(report.to_dict()), indent=2, allow_nan=False)


def report_payload(
    report: AuditReport, max_rows: int = 400, answers: bool = False, found: list[Any] | None = None
) -> dict[str, Any]:
    """Return what the interactive view needs: results, mistakes and the rows to check.

    By default only row numbers, IDs and reasons are included, never what a respondent said.
    `answers=True` adds example interviews, for showing the owner of the file their own data.
    """
    found = explain(report) if found is None else found
    data = report.to_dict()
    for check in data["checks"]:
        check.pop("flagged_indices", None)
    data["mistakes"] = as_dicts(found, answers, limit=100)
    reasons: dict[int, list[str]] = {}
    for m in found:
        for pos in m.rows:
            reasons.setdefault(pos, []).append(m.title)
    ranked = sorted(reasons.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    df = report._source_df
    ids = df[report._id_col] if df is not None and report._id_col in df.columns else None
    counted = df is not None and isinstance(df.index, pd.RangeIndex) and df.index.start == 0
    data["excel_rows"] = counted
    data["n_rows_to_check"] = len(reasons)
    data["flagged_rows"] = [
        {
            "row": pos + 2 if counted or df is None else df.index[pos],
            "id": None if ids is None else ids.iloc[pos],
            "reasons": why,
        }
        for pos, why in ranked[:max_rows]
    ]
    return _plain(data)


def render_markdown(report: AuditReport) -> str:
    """Render a short Markdown audit report."""
    lines = [
        f"# Survey audit: {report.dataset_name}",
        "",
        f"{report.n_rows:,} rows, {report.n_cols} columns.",
        "",
        "> Flags are reasons to look again. They are not proof of fraud or misconduct.",
        "",
        "| Check | Result | Rows flagged | Finding |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for r in report.results:
        lines.append(
            f"| `{r.name}` | {STATUS_WORDS[r.status]} | {len(r.flagged_indices):,} | {r.summary} |"
        )
    lines += ["", "## Notes"]
    for r in report.results:
        if r.notes:
            lines += ["", f"### {r.name}", ""] + [f"- {n}" for n in r.notes]
    return "\n".join(lines) + "\n"


def render_html(report: AuditReport, list_rows: bool = True) -> str:
    """Render the interactive report as one HTML file that works offline.

    `list_rows=False` leaves out the list of rows and IDs, for a page anyone can open.
    """
    web = files("surveyaudit") / "web"
    css = (web / "report.css").read_text(encoding="utf-8")
    js = (web / "report.js").read_text(encoding="utf-8")
    data = json.dumps(report_payload(report, 400 if list_rows else 0), allow_nan=False).replace(
        "<", "\\u003c"
    )
    name = html.escape(report.dataset_name)
    rows = "".join(
        f"<li>{STATUS_WORDS[r.status]}: {html.escape(r.summary)}</li>" for r in report.results
    )
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{name}: survey audit</title>\n<style>\n{css}\n</style>\n</head>\n"
        f'<body class="sa-page">\n<main id="report"></main>\n'
        f"<noscript><h1>{name}</h1><ul>{rows}</ul></noscript>\n"
        f'<script type="application/json" id="report-data">{data}</script>\n'
        f"<script>\n{js}\nSurveyReport.mount(document.getElementById('report'), "
        "JSON.parse(document.getElementById('report-data').textContent));\n</script>\n"
        "</body>\n</html>\n"
    )
