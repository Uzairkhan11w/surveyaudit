# surveyaudit

**Automated statistical quality assurance, integrity auditing, and high-frequency field checks for survey and socioeconomic microdata — in one open-source Python package.**

[![CI](https://github.com/Uzairkhan11w/surveyaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/Uzairkhan11w/surveyaudit/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/Docs%20%26%20Reports-surveyaudit.pages.dev-0f766e)](https://surveyaudit.pages.dev/)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-ff4b4b)](https://surveyaudit.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

**Live Demo Website & Reports:** https://surveyaudit.pages.dev/ · **Interactive CSV Uploader:** https://surveyaudit.streamlit.app/

---

## Why `surveyaudit`?

During field surveys and socioeconomic studies, bad data rarely fails loudly — it hides in **rounded ages**, **extreme sampling weights**, **cloned interviews**, **speeding interviewers**, **coded missingness (`-99`, `"DK"`)**, and **systematic non-response**.

Existing tools are fragmented across ecosystems:

| Capability | IPA `ipacheck` (Stata) | UNPD `DemoTools` (R) | **`surveyaudit` (Python)** |
| :--- | :---: | :---: | :---: |
| License / Cost | Requires paid Stata | Open-source (R) | **MIT Open-Source (Python)** |
| Demographic age heaping (Whipple, Myers) | — | ✅ | ✅ (with `0/5` avoidance check) |
| Sampling weight health (Kish `DEFF_w`, `n_eff`, Gini, ICC) | — | — | ✅ (overflow-safe + per-stratum) |
| High-Frequency Checks (duplicates, clones, speeders, straightlining, rules) | ✅ | — | ✅ (safe rules, zero `eval()`) |
| Enumerator anomalies + BH-FDR + stratum confounding check | Partial | — | ✅ |
| Guardrailed Benford's Law (suitability gates + Nigrini MAD) | — | — | ✅ |
| Leak-free CV Missing-at-Random (MAR) diagnostic | — | — | ✅ |
| Offline HTML report + CLI + Streamlit web UI | Logs/Excel | Functions | ✅ |

> **Ethical & Statistical Disclaimer:** All anomaly flags are **Statistical Review Flags — NOT proof of fraud or intentional misconduct.** Genuine area/cluster differences can trigger anomalies; always verify via supervisor back-checks and field context.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/Uzairkhan11w/surveyaudit.git
cd surveyaudit
pip install -e ".[dev,app]"
```

### 2. Run the CLI Demo (5 Seconds)
```bash
surveyaudit demo --out demo_report
```
This runs the full audit suite on an explicitly labeled **1,000-row synthetic household survey** with known planted defects and writes:
- `audit_report.html` (self-contained offline report with embedded charts)
- `audit_report.md` (GitHub-ready summary)
- `audit_report.json` (machine-readable CI artifact)
- `flagged_records.csv` (exact rows for supervisor callback, formula-injection-safe)

### 3. Audit Your Own Survey CSV
```bash
# Auto-detect columns:
surveyaudit run my_survey.csv --out my_report

# Or pass a declarative YAML config (see examples/sample_config.yaml):
surveyaudit run my_survey.csv --config examples/sample_config.yaml --out my_report
```

### 4. Python API
```python
import pandas as pd
from surveyaudit import LogicRule, SurveyAuditor, SurveyConfig

df = pd.read_csv("my_survey.csv")
config = SurveyConfig(
    id_col="interview_id",
    age_col="age",
    weight_col="sampling_weight",
    strata_col="district",
    psu_col="psu_id",
    enumerator_col="enumerator_id",
    duration_col="duration_minutes",
    outcome_col="monthly_expenditure",
    benford_cols=["monthly_expenditure", "age"],  # age is auto-skipped as unsuitable!
    battery_cols=["likert_1", "likert_2", "likert_3", "likert_4"],
    rules=[
        LogicRule(name="valid_age", column="age", op="between", value=(0, 115)),
        LogicRule(
            name="infant_not_employed",
            column="employed", op="eq", value=0,
            when_col="age", when_op="lt", when_value=5,
        ),
    ],
)

report = SurveyAuditor(df, config, dataset_name="Field Survey").run()
print(f"Score: {report.overall_score}/100 (Grade {report.overall_grade})")
report.to_html("audit_report.html")
flagged = report.flagged_records()
```

### 5. Launch the Interactive Web App
```bash
streamlit run app.py
```

---

## Verified Benchmark Output (`surveyaudit demo`, `n = 1,000`)

The synthetic MoSPI-style benchmark contains planted defects across every diagnostic dimension (*no confidential or private government microdata is bundled*):

| Check | Status | Score | Key Verified Finding |
| :--- | :---: | :---: | :--- |
| `age_heaping` | `FAIL` | 12.2 | Whipple = **247.4** (*Very Rough*), Myers = **30.3/90**, 3 invalid ages flagged |
| `survey_weights` | `FAIL` | 0.0 | Kish `DEFF_w` = **31.18** (`n_eff` = **32** of 998 — 3.2% efficiency), 2 invalid weights |
| `benford_digit_test` | `FAIL` | 40.7 | `monthly_expenditure` **PASS**, `fabricated_expense` **FAIL**, 3 unsuitable columns auto-skipped |
| `duplicates` | `FAIL` | 89.0 | 10 duplicate-ID rows + 12 cloned response fingerprints under distinct IDs |
| `interview_duration` | `FAIL` | 80.2 | 2 zero/negative, 62 speeders, 5 long outliers |
| `enumerator_anomalies` | `WARNING` | 70.0 | `ENUM_08` flagged (2 BH-FDR flags, survived within-stratum check); `ENUM_LOW` excluded (`n=6`) |
| `logic_rules` | `WARNING` | 92.8 | 18 violations across 16 rows caught via safe rule engine |
| `missingness` | `WARNING` | 93.5 | 51 hidden coded sentinels (`-99`, `DK`, `Refused`) + systematic MAR signal |
| `straightlining` | `PASS` | 92.5 | All 25 planted flatliners caught (2.5% rate, honestly below 5% warning cutoff) |
| `numeric_outliers` | `PASS` | 100.0 | 0 false positives on skewed expenditure after sentinel masking + `log10` transform |

A defect-free control survey (`generate_clean_survey(n=800, seed=42)`) scores Grade **A/B** with **zero `FAIL` checks**.

---

## Real-World Validation: India MoSPI PLFS 2024 (`n = 415,549` rows)

Audited **415,549 real person-level records** (16 core columns) from India's Periodic Labour Force Survey 2024 ([`Vonter/india-plf-survey`](https://github.com/Vonter/india-plf-survey), ODbL v1.0 — raw data not bundled; reproduce via [`examples/audit_real_plfs.py`](examples/audit_real_plfs.py)):

- **Runtime:** **6.5 seconds** end-to-end on a standard laptop.
- **Age Heaping:** Whipple's Index = **158.3** (*Rough*, `n = 222,628`), Myers' Blended Index = **14.1/90** (`n = 355,001`, peak on digit `0`), **0 invalid ages**, **0 logic-rule violations**.
- **Sampling Weights:** Kish `DEFF_w` = **2.97** (`n_eff` = **140,006** / 415,549 — 33.7% efficiency; Gini = 0.575). Top 5 states/UTs by `DEFF_w`: Bihar (3.19), Ladakh (3.01), Tripura (2.97), Jammu & Kashmir (2.67), Maharashtra (2.64). Cluster ICC across FSUs = **0.466**.
- **Guardrailed Benford & Real-Data Nuances:** `CWS Earnings (Salaried)` (89% zeros) was **auto-skipped** by Benford's zero-share gate and by our `MAD=0, IQR=0` outlier guard (eliminating **46,000+ false outlier flags**). Tightly clustered `MPCE` (`log10_span = 2.59`, peaked around ₹10k–20k) deviated from Benford (`MAD = 0.0599`) for legitimate economic reasons — reinforcing that Benford flags are screening signals, **not** proof of fraud.

### Sample Charts from the Offline HTML Report
![Audit Scorecard](https://raw.githubusercontent.com/Uzairkhan11w/surveyaudit/main/docs/assets/scorecard.png)

| Age Heaping (Myers' Blended Index) | Stratum Design Effect (`DEFF_w`) |
| :---: | :---: |
| ![Age Heaping](https://raw.githubusercontent.com/Uzairkhan11w/surveyaudit/main/docs/assets/age_heaping.png) | ![Weights by Stratum](https://raw.githubusercontent.com/Uzairkhan11w/surveyaudit/main/docs/assets/weights_stratum.png) |

| Natural Expenditure (Benford PASS) | Fabricated Expense (Benford FAIL) |
| :---: | :---: |
| ![Benford Pass](https://raw.githubusercontent.com/Uzairkhan11w/surveyaudit/main/docs/assets/benford_1.png) | ![Benford Fail](https://raw.githubusercontent.com/Uzairkhan11w/surveyaudit/main/docs/assets/benford_2.png) |

![Enumerator Diagnostics](https://raw.githubusercontent.com/Uzairkhan11w/surveyaudit/main/docs/assets/enumerators.png)

---

## Statistical & Engineering Safeguards
- **Algebraically verified indices:** Myers' Blended Index uses Shryock–Siegel weights `(d+1)` / `(9-d)` (verified `= 0.0` on linear declining populations); Whipple's flags *both* preference (`>= 105`) and avoidance (`< 95`).
- **Benford suitability gates:** Automatically skips bounded, ordinal, concentrated, small-`n`, or narrow-range columns; uses exact `Decimal` first-digit extraction and Nigrini's MAD.
- **Overflow-safe weighting math:** `kish_deff` and `gini_coefficient` scale by `max(w)` *before* summing/squaring.
- **Zero data leakage & security:** MAR cross-validation runs strictly inside `sklearn.pipeline.Pipeline` + `StratifiedKFold`; logic rules use explicit operators (no `eval()`); YAML uses `yaml.safe_load()`; HTML escapes all respondent text (`html.escape()`); exported CSVs neutralize spreadsheet formula injection; input DataFrames are never mutated.

---

## Documentation
- [`docs/methodology.md`](docs/methodology.md) — exact mathematical formulas, assumptions, references, and known limitations.
- [`examples/sample_config.yaml`](examples/sample_config.yaml) — annotated YAML configuration template.
- [`examples/audit_real_plfs.py`](examples/audit_real_plfs.py) — reproducible script for auditing India's MoSPI PLFS 2024 (ODbL v1.0).

## Running Tests & Publishing to PyPI
```bash
ruff check src tests app.py
pytest -v
python -m build
```

## License
MIT License — see [`LICENSE`](LICENSE).
