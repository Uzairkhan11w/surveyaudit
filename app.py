"""Interactive Streamlit web dashboard for surveyaudit.

Run with:
    pip install 'surveyaudit[app]'
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from surveyaudit import (
    SurveyAuditor,
    SurveyConfig,
    generate_clean_survey,
    generate_demo_survey,
    suggest_columns,
)
from surveyaudit.auditor import _sanitize_csv_cell
from surveyaudit.benchmark import default_demo_rules
from surveyaudit.report import render_html, render_json, render_markdown

st.set_page_config(page_title="surveyaudit — Survey Quality Auditor", layout="wide")

st.title("surveyaudit")
st.caption(
    "Automated statistical quality assurance, demographic age-heaping checks, "
    "weighting diagnostics, guardrailed Benford's Law, and High-Frequency Field Checks."
)

st.info(
    "**Ethical & Statistical Note:** Statistical review flags are diagnostic indicators — "
    "**not** proof of fraud or misconduct. Always verify flags via supervisor back-checks."
)

source = st.sidebar.radio(
    "Choose survey data source",
    ["Demo (synthetic, planted defects)", "Demo (clean baseline)", "Upload your own CSV"],
)

df: pd.DataFrame | None = None
dataset_name = "Survey Dataset"
use_demo_rules = False

if source == "Demo (synthetic, planted defects)":
    n_rows = st.sidebar.slider("Synthetic interviews", min_value=300, max_value=2000, value=1000)
    df, _, _ = generate_demo_survey(n=n_rows, seed=42)
    dataset_name = "Synthetic MoSPI-Style Benchmark (Planted Defects)"
    use_demo_rules = True
elif source == "Demo (clean baseline)":
    n_rows = st.sidebar.slider("Synthetic interviews", min_value=300, max_value=2000, value=800)
    df, _ = generate_clean_survey(n=n_rows, seed=42)
    dataset_name = "Synthetic Clean Baseline Survey"
    use_demo_rules = True
else:
    uploaded = st.sidebar.file_uploader("Upload survey CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            dataset_name = uploaded.name
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read CSV file: {exc}")

if df is None:
    st.write("Upload a CSV file in the sidebar or pick one of the built-in synthetic demos.")
    st.stop()

if len(df) == 0 or len(df.columns) == 0:
    st.warning("The loaded dataset is empty. Please upload a CSV with rows and columns.")
    st.stop()

def _safe_display_df(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert mixed object columns to strings strictly for PyArrow/Streamlit display."""
    out = frame.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]):
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else str(v))
    return out


st.subheader(f"Dataset Preview: {dataset_name} ({len(df):,} rows × {len(df.columns)} columns)")
st.dataframe(_safe_display_df(df.head(8)), use_container_width=True)

hints = suggest_columns(df)
none_opt = ["(None)"] + [str(c) for c in df.columns]


def _pick_index(suggested: str | None) -> int:
    if suggested and suggested in none_opt:
        return none_opt.index(suggested)
    return 0


with st.sidebar.expander("Column Mapping (auto-detected)", expanded=True):
    id_pick = st.selectbox("Interview / Row ID", none_opt, index=_pick_index(hints["id_col"]))
    age_pick = st.selectbox("Age column", none_opt, index=_pick_index(hints["age_col"]))
    wt_pick = st.selectbox("Sampling weight", none_opt, index=_pick_index(hints["weight_col"]))
    strata_pick = st.selectbox(
        "Stratum / District", none_opt, index=_pick_index(hints["strata_col"])
    )
    psu_pick = st.selectbox("PSU / Cluster", none_opt, index=_pick_index(hints["psu_col"]))
    enum_pick = st.selectbox(
        "Enumerator / Interviewer", none_opt, index=_pick_index(hints["enumerator_col"])
    )
    dur_pick = st.selectbox("Duration column", none_opt, index=_pick_index(hints["duration_col"]))
    out_pick = st.selectbox(
        "Primary numeric outcome", none_opt, index=_pick_index(hints["outcome_col"])
    )

    all_cols = [str(c) for c in df.columns]
    default_bf = (
        [c for c in ["monthly_expenditure", "fabricated_expense", "age", "likert_trust_1",
                     "fixed_stipend"] if c in all_cols]
        if use_demo_rules
        else [c for c in hints["benford_cols"] if c in all_cols]
    )
    bf_cols = st.multiselect("Benford candidate columns (auto-gated)", all_cols, default=default_bf)
    bat_cols = st.multiselect(
        "Likert / matrix battery columns",
        all_cols,
        default=[c for c in hints["battery_cols"] if c in all_cols],
    )
    num_cols = st.multiselect(
        "Numeric outlier audit columns",
        all_cols,
        default=[c for c in hints["numeric_audit_cols"] if c in all_cols],
    )

min_dur_val = st.sidebar.number_input(
    "Minimum plausible duration (0 = auto fence)", min_value=0.0, value=0.0, step=1.0
)

if st.button("Run Survey Quality Audit", type="primary"):
    cfg = SurveyConfig(
        id_col=None if id_pick == "(None)" else id_pick,
        age_col=None if age_pick == "(None)" else age_pick,
        weight_col=None if wt_pick == "(None)" else wt_pick,
        strata_col=None if strata_pick == "(None)" else strata_pick,
        psu_col=None if psu_pick == "(None)" else psu_pick,
        enumerator_col=None if enum_pick == "(None)" else enum_pick,
        duration_col=None if dur_pick == "(None)" else dur_pick,
        outcome_col=None if out_pick == "(None)" else out_pick,
        benford_cols=bf_cols,
        battery_cols=bat_cols,
        numeric_audit_cols=num_cols,
        rules=default_demo_rules() if use_demo_rules else [],
        min_duration_minutes=min_dur_val if min_dur_val > 0.0 else None,
    )
    with st.spinner("Running statistical audits..."):
        report = SurveyAuditor(df, cfg, dataset_name=dataset_name).run()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f"{report.overall_score:.1f}/100")
    c2.metric("Grade", report.overall_grade)
    c3.metric("Status", report.overall_status)
    c4.metric("Flagged Rows", f"{len(report.flagged_records()):,}")

    st.subheader("Executive Scorecard")
    summary_df = pd.DataFrame(
        [
            {
                "Check": r.name,
                "Category": r.category,
                "Status": r.status,
                "Score": None if r.score is None else round(r.score, 1),
                "Flagged": len(r.flagged_indices),
                "Summary": r.summary,
            }
            for r in report.results
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Detailed Check Results")
    for r in report.results:
        score_str = f"{r.score:.1f}/100" if r.score is not None else "Skipped"
        with st.expander(f"[{r.status}] {r.name} — {score_str}", expanded=(r.status == "FAIL")):
            st.write(r.summary)
            if r.metrics:
                st.json(r.metrics)
            for t_name, t_rows in r.tables.items():
                if t_rows:
                    st.markdown(f"**{t_name.replace('_', ' ').title()}**")
                    st.dataframe(
                        _safe_display_df(pd.DataFrame(t_rows)),
                        use_container_width=True,
                        hide_index=True,
                    )
            for note in r.notes:
                st.caption(f"Note: {note}")

    st.subheader("Export Reports & Flagged Rows")
    flagged = report.flagged_records().copy()
    for col in flagged.columns:
        if pd.api.types.is_object_dtype(flagged[col]) or pd.api.types.is_string_dtype(
            flagged[col]
        ):
            flagged[col] = flagged[col].map(_sanitize_csv_cell)

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "HTML Report",
        data=render_html(report).encode("utf-8"),
        file_name="audit_report.html",
        mime="text/html",
        use_container_width=True,
    )
    d2.download_button(
        "Markdown",
        data=render_markdown(report).encode("utf-8"),
        file_name="audit_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    d3.download_button(
        "JSON",
        data=render_json(report).encode("utf-8"),
        file_name="audit_report.json",
        mime="application/json",
        use_container_width=True,
    )
    d4.download_button(
        "Flagged CSV",
        data=flagged.to_csv(index=False).encode("utf-8-sig"),
        file_name="flagged_records.csv",
        mime="text/csv",
        use_container_width=True,
    )
