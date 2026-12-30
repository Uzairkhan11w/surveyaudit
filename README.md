# surveyaudit

Find the mistakes in a survey, in plain words: what is wrong, where it is and how to fix it.

**[Open the tool](https://surveyaudit.pages.dev/)** · [Methods](docs/methodology.md) · [Changelog](CHANGELOG.md)

[![CI](https://github.com/Uzairkhan11w/surveyaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/Uzairkhan11w/surveyaudit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2f50f5.svg)](LICENSE)

![The surveyaudit tool: two copied interviews marked in a 3D field of 700 blocks, with their identical answers shown side by side](docs/assets/website.jpg)

Drop in a CSV and every row becomes a block. The rows with mistakes rise out of the field, and each mistake is explained with the real answers: "Age is 78, but Parent's age is 71. Nobody is older than their own parent." You can download the list of rows to check, with the reason beside each one. The page runs this Python package inside your browser, so the file is never uploaded.

## The ten checks

| Check | Looks for | Method |
| --- | --- | --- |
| Rounded ages | 30, 35, 40 given in place of real ages | Whipple and Myers indices, cluster-robust intervals |
| Copied interviews | Repeated IDs, clones, clones with an answer changed | Matches weighted by rarity (Fellegi–Sunter) |
| Unusual interviewer | Work that differs from colleagues in the same villages | Cochran–Mantel–Haenszel, van Elteren, false discovery rate |
| Rushed interviews | Interviews too short to be real | Robust z-scores on the log scale |
| Missing answers | -99 hiding as a number; refusals with a pattern | Cross-validated logistic regression |
| People who count too much | A few people counting for far too much | Kish design effect, intraclass correlation |
| Impossible answers | Rules you write | Fixed operators, no `eval` |
| Same answer every time | Rating questions nobody read | Wilson interval |
| Amounts that look made up | Money amounts that look invented | Benford's Law, judged against simulation |
| Numbers far from the rest | Slipped decimals, extra zeros | Median-based z-scores |

A flag is a reason to look again. It is not proof of misconduct.

## How often it is wrong

Measured on simulated surveys where the truth is known (`python validation/measure.py`):

| Interviews | 200 | 500 | 1,000 | 3,000 |
| --- | ---: | ---: | ---: | ---: |
| Honest surveys with a false alarm in any check | 8.5% | 12% | 7.5% | 6.5% |

With one problem hidden in 1,000 interviews, it caught every planted copy, edited copy, repeated ID, rushed interview, hidden code and careless interviewer. It caught 10% of people rounding their age 97% of the time, and 5% only half the time. Real surveys are messier than simulations.

17 statistics are recomputed in base R by [`validation/cross_check.R`](validation/cross_check.R), and all agree.

## An example on real data

India's Periodic Labour Force Survey 2024 records the ages of 415,549 people. 9,888 of them are 30 and 3,917 are 31. People round their age, and the rounding falls steadily with schooling:

| Schooling (adults 23 to 62) | Whipple's index | 95% interval |
| --- | ---: | ---: |
| None | 197 | 194 to 200 |
| 1 to 5 years | 175 | 172 to 178 |
| 6 to 10 years | 155 | 154 to 157 |
| 11 to 12 years | 139 | 136 to 142 |
| 13 years or more | 129 | 127 to 131 |

100 means no rounding; 500 means every age ends in 0 or 5. One person often answers for the whole household, so this is the schooling of the person described, not always of the person speaking. The data is the [open release by Vonter](https://github.com/Vonter/india-plf-survey) (ODbL) and is not included here. [`examples/audit_real_plfs.py`](examples/audit_real_plfs.py) reproduces every figure.

## Use it from Python

```bash
pip install git+https://github.com/Uzairkhan11w/surveyaudit
surveyaudit demo --out demo_report          # an invented survey with planted problems
surveyaudit run survey.csv --out my_report  # your own file; columns are guessed
```

```python
import pandas as pd
from surveyaudit import LogicRule, SurveyAuditor, SurveyConfig

df = pd.read_csv("survey.csv")
config = SurveyConfig(
    id_col="interview_id",
    age_col="age",
    enumerator_col="interviewer",
    psu_col="village",
    duration_col="minutes",
    rules=[LogicRule(name="younger", column="age", op="lt", compare_col="parent_age")],
)
report = SurveyAuditor(df, config).run()
report.to_html("report.html")   # one file, opens offline
report.flagged_records()        # the rows to look at, and why
```

[`examples/sample_config.yaml`](examples/sample_config.yaml) shows every setting.

## Related tools

- [iehfc](https://dimewiki.worldbank.org/Iehfc) (World Bank, R) and [ipacheck](https://github.com/PovertyAction/high-frequency-checks) (IPA, Stata) run checks during data collection.
- [DemoTools](https://github.com/timriffe/DemoTools) (R) goes much deeper on demographic data.

surveyaudit adds sampling weights, digit tests and near-copies, needs nothing installed, and reports its own error rates.

## Working on it

```bash
pip install -e ".[dev]"
pytest
python scripts/build_site.py   # rebuild the website from the package
python scripts/serve_site.py   # preview it at http://localhost:8788
```

MIT licence. Made by Uzair Javid Khan.
