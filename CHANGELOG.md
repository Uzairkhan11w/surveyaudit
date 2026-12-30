# Changelog

## 0.2.0 (30 December 2026)

Maintenance update.

- The website is now the tool itself. It runs the package inside the browser, shows every row in 3D, and raises the ones to check. The file is never uploaded.
- Each mistake is explained in plain words (`surveyaudit.explain`): what it is, the answers that show it, the row it is on in Excel, and what to do. The statistics are under "All ten checks".
- Three sample surveys: one careless interviewer, many mistakes, and none.
- Near-copies are found: interviews copied with an answer or two changed.
- Interviewers are compared with colleagues in the same places. `within_stratum_p` in the interviewer table is now `matched_p`, with `matched_on` naming the comparison.
- The cluster correlation uses one row per household when a household ID is given.
- Digit tests compare each sample with simulated samples of the same size.
- Whipple's index has weighted and cluster-robust intervals.
- `validation/` measures false alarm and detection rates, and compares 17 statistics with base R.
- `to_html(path, list_rows=False)` writes a report that lists no individual rows, for public pages.
- The website replaces the Streamlit app, and `matplotlib` is no longer needed.

## 0.1.0 (28 December 2026)

First release.
