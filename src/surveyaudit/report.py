"""Self-contained offline HTML (embedded PNG charts), Markdown, and JSON exporters.

Security note:
    Every respondent/dataset text value rendered into HTML is escaped with
    html.escape() to prevent XSS if raw survey responses contain HTML or scripts.
    No external CDNs are referenced so reports open cleanly offline.
"""

from __future__ import annotations

import base64
import html
import io
import json
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from surveyaudit.auditor import AuditReport
    from surveyaudit.results import CheckResult

_STATUS_COLOR = {
    "PASS": "#0f766e",
    "WARNING": "#d97706",
    "FAIL": "#dc2626",
    "SKIPPED": "#64748b",
    "SKIPPED_UNSUITABLE": "#64748b",
}

_STATUS_BG = {
    "PASS": "#ccfbf1",
    "WARNING": "#fef3c7",
    "FAIL": "#fee2e2",
    "SKIPPED": "#e2e8f0",
    "SKIPPED_UNSUITABLE": "#e2e8f0",
}


def _fig_to_data_uri(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135, bbox_inches="tight")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _chart_scorecard(report: AuditReport) -> str | None:
    active = [r for r in report.results if r.is_applicable and r.score is not None]
    if not active:
        return None
    active_sorted = sorted(active, key=lambda r: float(r.score))
    labels = [r.name.replace("_", " ").title() for r in active_sorted]
    scores = [float(r.score) for r in active_sorted]
    colors = [_STATUS_COLOR[r.status] for r in active_sorted]

    fig, ax = plt.subplots(figsize=(7.2, max(2.8, 0.42 * len(labels) + 0.9)))
    bars = ax.barh(labels, scores, color=colors, height=0.62)
    ax.set_xlim(0, 108)
    ax.axvline(85, color="#94a3b8", linestyle="--", linewidth=1.0, label="PASS guide (85)")
    for bar, s in zip(bars, scores):
        ax.text(s + 1.5, bar.get_y() + bar.get_height() / 2, f"{s:.0f}", va="center", fontsize=9)
    ax.set_xlabel("Check Quality Score (0–100)")
    ax.set_title("Audit Scorecard by Active Check", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    return _fig_to_data_uri(fig)


def _chart_age_heaping(res: CheckResult) -> str | None:
    rows = res.tables.get("myers_digit_profile")
    if not rows:
        return None
    digits = [r["digit"] for r in rows]
    pcts = [r["percent"] for r in rows]
    colors = ["#dc2626" if abs(p - 10.0) >= 3.0 else "#2563eb" for p in pcts]

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(digits, pcts, color=colors, width=0.68)
    ax.axhline(10.0, color="#111827", linestyle="--", linewidth=1.3, label="Expected uniform (10%)")
    ax.set_xticks(digits)
    ax.set_xlabel("Terminal Age Digit (0–9)")
    ax.set_ylabel("Myers' Blended Share (%)")
    ax.set_title("Age-Heaping Profile (Myers' Blended Index)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    return _fig_to_data_uri(fig)


def _chart_weights_lorenz(report: AuditReport, res: CheckResult) -> str | None:
    if report._source_df is None or res.status == "SKIPPED":
        return None
    # Locate weight column from flagged/source metadata safely
    stratum_rows = res.tables.get("stratum_weights")
    if stratum_rows:
        labels = [str(r["stratum"]) for r in stratum_rows]
        deffs = [float(r["deff_w"]) for r in stratum_rows]
        colors = ["#dc2626" if d >= 3.5 else "#d97706" if d >= 2.0 else "#0f766e" for d in deffs]
        fig, ax = plt.subplots(figsize=(6.2, 3.1))
        ax.bar(labels, deffs, color=colors, width=0.58)
        ax.axhline(1.0, color="#111827", linestyle=":", linewidth=1.2, label="Ideal (DEFF = 1.0)")
        ax.axhline(2.0, color="#d97706", linestyle="--", linewidth=1.0, label="Warning (2.0)")
        ax.set_ylabel("Kish DEFF_w")
        ax.set_title("Unequal-Weighting Design Effect by Stratum", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        return _fig_to_data_uri(fig)
    return None


def _chart_benford(res: CheckResult) -> list[tuple[str, str]]:
    charts: list[tuple[str, str]] = []
    for key, rows in res.tables.items():
        if not key.startswith("benford_") or key == "benford_columns":
            continue
        col_name = key[len("benford_") :]
        digits = [r["digit"] for r in rows]
        obs = [r["observed_pct"] for r in rows]
        exp = [r["expected_pct"] for r in rows]

        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        ax.bar(digits, obs, color="#2563eb", alpha=0.78, width=0.62, label="Observed %")
        ax.plot(digits, exp, color="#dc2626", marker="o", linewidth=2.0, label="Benford Expected %")
        ax.set_xticks(digits)
        ax.set_xlabel("First Significant Digit (1–9)")
        ax.set_ylabel("Frequency (%)")
        ax.set_title(f"Benford's Law: {col_name}", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        charts.append((col_name, _fig_to_data_uri(fig)))
    return charts


def _chart_enumerators(res: CheckResult) -> str | None:
    rows = res.tables.get("enumerator_summary")
    if not rows:
        return None
    active = [r for r in rows if not r.get("low_n_excluded")]
    if not active:
        return None
    names = [str(r["enumerator"]) for r in active]
    durs = [r["median_duration"] for r in active]
    dks = [r["dk_refusal_pct"] for r in active]
    has_dur = all(d is not None for d in durs)
    colors = ["#dc2626" if r["n_fdr_flags"] > 0 else "#0f766e" for r in active]

    fig, axes = plt.subplots(1, 2 if has_dur else 1, figsize=(8.2 if has_dur else 5.8, 3.2))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    idx = 0
    if has_dur:
        ax = axes[idx]
        ax.barh(names, durs, color=colors, height=0.6)
        ax.set_xlabel("Median Duration")
        ax.set_title("Enumerator Median Duration", fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        idx += 1

    ax2 = axes[idx]
    ax2.barh(names, dks, color=colors, height=0.6)
    ax2.set_xlabel("DK / Refusal Rate (%)")
    ax2.set_title("Enumerator DK / Refusal % (Red = FDR Flag)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _render_html_table(rows: list[dict[str, Any]], max_rows: int = 30) -> str:
    if not rows:
        return ""
    cols = list(rows[0].keys())
    head = "".join(f"<th>{_esc(c)}</th>" for c in cols)
    body_rows = []
    for r in rows[:max_rows]:
        cells = "".join(f"<td>{_esc(r.get(c))}</td>" for c in cols)
        body_rows.append(f"<tr>{cells}</tr>")
    extra = (
        f"<p class='note'>Showing first {max_rows} of {len(rows)} rows.</p>"
        if len(rows) > max_rows
        else ""
    )
    return (
        f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table></div>{extra}"
    )


def render_json(report: AuditReport) -> str:
    """Serialize report to pretty JSON."""
    return json.dumps(report.to_dict(), indent=2, default=str)


def render_markdown(report: AuditReport) -> str:
    """Render a clean GitHub-friendly Markdown audit report."""
    lines = [
        f"# Survey Quality Audit Report: {report.dataset_name}",
        "",
        f"- **Rows × Columns:** {report.n_rows:,} × {report.n_cols}",
        f"- **Overall Score:** **{report.overall_score:.1f} / 100** "
        f"(Grade **{report.overall_grade}** — `{report.overall_status}`)",
        "",
        "> **Ethical Disclaimer:** Statistical review flags are diagnostic indicators — "
        "**not** proof of fraud or intentional misconduct. Always corroborate with field checks.",
        "",
        "## Scorecard Summary",
        "",
        "| Check | Category | Status | Score | Flagged Rows | Summary |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in report.results:
        sc = f"{r.score:.1f}" if r.score is not None else "N/A"
        lines.append(
            f"| `{r.name}` | {r.category} | **{r.status}** | {sc} | "
            f"{len(r.flagged_indices)} | {r.summary} |"
        )

    lines.append("")
    lines.append("## Detailed Findings & Statistical Notes")
    for r in report.results:
        lines.append(f"\n### {r.name} (`{r.status}`)")
        lines.append(r.summary)
        if r.notes:
            lines.append("")
            for n in r.notes:
                lines.append(f"- *{n}*")
    lines.append("")
    return "\n".join(lines)


def render_html(report: AuditReport) -> str:
    """Render a self-contained offline HTML report with embedded PNG charts."""
    scorecard_uri = _chart_scorecard(report)
    charts_by_check: dict[str, list[tuple[str, str]]] = {}

    age_res = report.get_result("age_heaping")
    if age_res:
        u = _chart_age_heaping(age_res)
        if u:
            charts_by_check["age_heaping"] = [("Age-Heaping Profile", u)]

    wt_res = report.get_result("survey_weights")
    if wt_res:
        u = _chart_weights_lorenz(report, wt_res)
        if u:
            charts_by_check["survey_weights"] = [("Stratum Design Effect", u)]

    bf_res = report.get_result("benford_digit_test")
    if bf_res:
        bf_charts = _chart_benford(bf_res)
        if bf_charts:
            charts_by_check["benford_digit_test"] = bf_charts

    en_res = report.get_result("enumerator_anomalies")
    if en_res:
        u = _chart_enumerators(en_res)
        if u:
            charts_by_check["enumerator_anomalies"] = [("Enumerator Diagnostics", u)]

    summary_rows_html = []
    for r in report.results:
        fg = _STATUS_COLOR[r.status]
        bg = _STATUS_BG[r.status]
        sc = f"{r.score:.1f}" if r.score is not None else "—"
        summary_rows_html.append(
            f"<tr><td><strong>{_esc(r.name)}</strong></td>"
            f"<td>{_esc(r.category)}</td>"
            f"<td><span class='badge' style='color:{fg};background:{bg}'>"
            f"{_esc(r.status)}</span></td>"
            f"<td>{_esc(sc)}</td>"
            f"<td>{len(r.flagged_indices)}</td>"
            f"<td>{_esc(r.summary)}</td></tr>"
        )

    cards_html = []
    for r in report.results:
        fg = _STATUS_COLOR[r.status]
        bg = _STATUS_BG[r.status]
        sc = f"{r.score:.1f} / 100" if r.score is not None else "Skipped (excluded from score)"
        metric_items = "".join(
            f"<div class='metric'><span>{_esc(k)}</span><strong>{_esc(v)}</strong></div>"
            for k, v in r.metrics.items()
        )
        chart_html = "".join(
            f"<figure><img src='{uri}' alt='{_esc(title)}'></figure>"
            for title, uri in charts_by_check.get(r.name, [])
        )
        tables_html = "".join(
            f"<h4>{_esc(t_name.replace('_', ' ').title())}</h4>{_render_html_table(t_rows)}"
            for t_name, t_rows in r.tables.items()
            if not t_name.startswith("benford_") or t_name == "benford_columns"
        )
        notes_html = (
            "<ul class='notes'>" + "".join(f"<li>{_esc(n)}</li>" for n in r.notes) + "</ul>"
            if r.notes
            else ""
        )
        metrics_block = f"<div class='metrics'>{metric_items}</div>" if metric_items else ""
        cards_html.append(
            f"<section class='card'>"
            f"<div class='card-head'><h3>{_esc(r.name.replace('_', ' ').title())}</h3>"
            f"<span class='badge' style='color:{fg};background:{bg}'>"
            f"{_esc(r.status)} · {_esc(sc)}</span></div>"
            f"<p class='summary'>{_esc(r.summary)}</p>"
            f"{metrics_block}"
            f"{chart_html}{tables_html}{notes_html}"
            f"</section>"
        )

    overall_fg = _STATUS_COLOR[report.overall_status]
    overall_bg = _STATUS_BG[report.overall_status]
    scorecard_img = (
        f"<figure class='hero-chart'><img src='{scorecard_uri}' alt='Scorecard Chart'></figure>"
        if scorecard_uri
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>surveyaudit Report — {_esc(report.dataset_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; line-height: 1.5; }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  header {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
            padding: 24px 28px; margin-bottom: 20px; display: flex; flex-wrap: wrap;
            justify-content: space-between; align-items: center; gap: 16px; }}
  h1 {{ margin: 0 0 6px 0; font-size: 1.55rem; }}
  .meta {{ color: #475569; font-size: 0.92rem; }}
  .score-box {{ text-align: center; background: {overall_bg}; color: {overall_fg};
                padding: 12px 24px; border-radius: 10px; min-width: 140px; }}
  .score-box .big {{ font-size: 2rem; font-weight: 800; line-height: 1.1; }}
  .disclaimer {{ background: #fffbeb; border: 1px solid #fcd34d; color: #78350f;
                 padding: 12px 16px; border-radius: 8px; margin-bottom: 20px; font-size: 0.9rem; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
           padding: 20px 24px; margin-bottom: 18px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center;
                flex-wrap: wrap; gap: 8px; border-bottom: 1px solid #f1f5f9;
                padding-bottom: 10px; }}
  h3 {{ margin: 0; font-size: 1.15rem; }}
  h4 {{ margin: 16px 0 8px 0; font-size: 0.95rem; color: #334155; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }}
  .summary {{ font-size: 0.98rem; margin: 12px 0; }}
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
              gap: 10px; margin: 12px 0; }}
  .metric {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
             padding: 8px 12px; font-size: 0.85rem; }}
  .metric span {{ display: block; color: #64748b; font-size: 0.76rem; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 6px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  figure {{ margin: 14px 0; text-align: center; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 8px; }}
  .notes {{ color: #475569; font-size: 0.85rem; margin: 12px 0 0 0; padding-left: 18px; }}
  .note {{ color: #64748b; font-size: 0.8rem; font-style: italic; }}
  footer {{ text-align: center; color: #64748b; font-size: 0.8rem; margin-top: 24px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>surveyaudit Report: {_esc(report.dataset_name)}</h1>
      <div class="meta">{report.n_rows:,} interviews &middot; {report.n_cols} variables &middot;
        Self-contained offline audit report</div>
    </div>
    <div class="score-box">
      <div class="big">{report.overall_score:.1f}</div>
      <div>Grade {_esc(report.overall_grade)} &middot; {_esc(report.overall_status)}</div>
    </div>
  </header>

  <div class="disclaimer">
    <strong>Ethical &amp; Statistical Note:</strong> Flags highlight records and patterns
    warranting supervisor review — they are <strong>not</strong> proof of fraud or misconduct.
    Skipped or unsuitable checks are excluded from the weighted scorecard denominator.
  </div>

  <section class="card">
    <div class="card-head"><h3>Executive Scorecard</h3></div>
    {scorecard_img}
    <div class="table-wrap">
      <table>
        <thead><tr><th>Check</th><th>Category</th><th>Status</th><th>Score</th>
        <th>Flagged Rows</th><th>Summary</th></tr></thead>
        <tbody>{''.join(summary_rows_html)}</tbody>
      </table>
    </div>
  </section>

  {''.join(cards_html)}

  <footer>Generated by <strong>surveyaudit</strong>
    (open-source Python survey quality toolkit).</footer>
</div>
</body>
</html>
"""
