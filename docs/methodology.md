# Methods

What each check computes, when it raises an alarm, and what it cannot see. Written for version 0.2.0.

One rule runs through all ten checks: **an alarm needs a gap that is large enough to matter and too large to be chance.** Either condition alone produces noise. A small survey shows big gaps by luck, and a big survey makes trivial gaps "significant".

## 1. Rounded ages (`age.py`)

**Whipple's index** over ages 23 to 62:

$$W = 500 \cdot \frac{\text{people whose age ends in 0 or 5}}{\text{all people aged 23 to 62}}$$

100 means no rounding, 500 means every age ends in 0 or 5. The index equals exactly 100 for any population that declines in a straight line with age.

$W/500$ is a ratio estimate, so its standard error comes from Taylor linearisation. When a village or cluster column is given, residuals are summed within clusters first, because people in one village tend to round alike. If weights are given, a weighted index is reported too.

**Myers' blended index** over ages 10 to 89 (Shryock–Siegel weights) covers all ten digits, on the 0 to 90 scale. It is never exactly zero in a sample. A thousand honest people score about 4, two hundred about 9. The observed value is therefore compared with simulated samples of the same size that have no digit preference.

| Alarm | Whipple | Myers |
| --- | --- | --- |
| Problem | 125 or more, or under 80, and the 99% interval excludes 100 | 20 or more, and simulated p < 0.01 |
| Check | 110 or more, or under 90, same evidence | 10 or more, same evidence |

## 2. Copied interviews (`hfc.py`)

- **Repeated IDs**, after trimming spaces and ignoring case.
- **Exact copies**: every answer identical under a different ID. Interviewer, time and weight columns are left out of the comparison.
- **Near-copies**: at least 85% of answers identical (Kuriakose & Robbins 2016), with at least ten questions that vary.

Pew Research Center (Simmons et al. 2016) showed that an 85% rule alone also flags honest surveys in which most people answer alike. So agreement is weighed as in record linkage (Fellegi & Sunter 1969): matching on a rare answer is strong evidence, matching on a common one is weak. A pair counts only if

$$\binom{n}{2} \cdot 2^{-\text{information in the match}} < 0.01$$

Questions that repeat each other's information (age and parent's age) are not counted twice. Each question is credited only with what it adds to the earlier question that predicts it best. This corrects for dependence between pairs of questions, not for more complicated patterns.

If a household ID is given, matches inside one household are ignored, since twins and siblings share many answers. In files over 4,000 rows near-copies are searched within each interviewer's work only.

## 3. Interviewer patterns (`enumerator.py`)

Interviewers work in different places, so a plain comparison confuses the interviewer with the village. Each interviewer is compared with colleagues **in the same village** if they overlap there, otherwise in the same district, otherwise overall.

| Measure | Test | Smallest gap reported |
| --- | --- | --- |
| Refusals and "don't know" | Cochran–Mantel–Haenszel | 5 points more |
| Copied rows | Cochran–Mantel–Haenszel | 5 points more |
| Same answer throughout | Cochran–Mantel–Haenszel | 10 points more |
| Interview length | van Elteren (stratified Wilcoxon) | 0.8 SD shorter |
| Main answer | van Elteren | 0.5 SD either way |

All tests in a run share a Benjamini–Hochberg false discovery rate of 5%. Interviewers with fewer than 15 interviews are not tested. One flagged interviewer gives "check", two or more give "problem".

## 4. Interview length (`hfc.py`)

Zero and negative times are always flagged. Positive times are screened on the log scale with a robust z-score (median and MAD); below −3.5 is rushed, above 3.5 is unusually long. Anything under a quarter of the median, or under a minimum you set, is also rushed. A stray value or two in a thousand does not raise an alarm.

## 5. Missing answers (`missingness.py`)

- Codes such as −99, 999, "DK" and "Refused" are counted as missing. A positive code such as 999 counts only when it lies well above every other value in its column, so a real income of 999 survives.
- For each question with 5% to 95% missing, a logistic regression predicts who skipped from all other answers, scored by five-fold cross-validation with all preprocessing inside the folds. An alarm needs an AUC of at least 0.65 and p < 0.01.

This can show that skipping is not random. No analysis of the file alone can show whether people skipped because of the missing answer itself.

## 6. Sampling weights (`weights.py`)

$$\text{DEFF}_w = \frac{n \sum w_i^2}{(\sum w_i)^2}, \qquad n_{\text{eff}} = \frac{n}{\text{DEFF}_w}$$

This is Kish's factor for unequal weights only. It is high by design in surveys that oversample small states. If a cluster column and a main answer are given, the intraclass correlation is estimated by one-way ANOVA.

**Household answers in a file of persons.** Spending is one answer per household, repeated on every member's row. Treating those rows as separate observations makes villages look far more alike than they are. When a household ID is given and the answer never varies inside households, one row per household is used. On the 2024 labour force survey the correlation is 0.330.

## 7. First digits of amounts (`benford.py`)

Benford's Law is tested only on columns where it can hold: at least 100 positive amounts, spread over at least two orders of magnitude (and a standard deviation of at least 0.45 on the log10 scale), at least 20 distinct values, no single value above 25%, and not an age, code, rating or date.

The usual cut-off, a mean absolute deviation (MAD) above 0.015, was designed for thousands of records. With 200 perfectly honest amounts, more than half of all samples exceed it. An alarm therefore also needs the MAD to exceed 99% of simulated Benford samples of the same size. The result is never worse than "check", because honest prices and fixed payments break the law too.

## 8. Same answer throughout, rules, extreme values

- **Same answer throughout**: the share of people giving one answer to every rating question. "Check" when the lower end of its Wilson interval passes 5%, "problem" at 15%.
- **Rules** you write (`age` between 0 and 115, `age` less than `parent_age`) run through a fixed list of operators. Nothing is passed to `eval`.
- **Extreme values**: median-based z-scores beyond 3.5, on the log scale for skewed positive amounts, after removing missing-value codes.

## Accuracy

`validation/measure.py` simulates surveys in which the truth is known. The honest ones have interviewers with different speeds, richer and poorer villages, correlated opinions and a few ordinary refusals. Results are in [`validation/results.json`](../validation/results.json) and on the [website](https://surveyaudit.pages.dev/#accuracy).

`validation/cross_check.R` recomputes 17 statistics in base R from the same data. All agree. One of them, the standard error of Whipple's index, is compared with a jackknife, which should be close but not identical (7.711 and 7.727).

## Known limits

1. The accuracy figures come from simulations. They say how the checks behave under stated conditions, not how they will do on your survey.
2. Nothing here proves misconduct. A flag is a reason to call back.
3. An interviewer who invents plausible, varied answers will not be found.
4. Some flagged rows are innocent. When 5% of people gave one answer throughout, about 40% of the rows listed were people who honestly agreed with every item.
5. Rounding by 5% of people is caught only about half the time in a survey of 1,000.
6. One file at a time. Household and person files are not linked.

## References

- Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B* 57.
- Fellegi, I. & Sunter, A. (1969). A theory for record linkage. *JASA* 64.
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Kuriakose, N. & Robbins, M. (2016). Don't get duped: fraud through duplication in public opinion surveys. *Statistical Journal of the IAOS* 32.
- Mantel, N. & Haenszel, W. (1959). Statistical aspects of the analysis of data from retrospective studies of disease. *JNCI* 22.
- Nigrini, M. (2012). *Benford's Law*. Wiley.
- Shryock, H. & Siegel, J. (1976). *The Methods and Materials of Demography*. Academic Press.
- Simmons, K., Mercer, A., Schwarzer, S. & Kennedy, C. (2016). [Evaluating a new proposal for detecting data falsification in surveys](https://www.pewresearch.org/methods/2016/02/23/evaluating-a-new-proposal-for-detecting-data-falsification-in-surveys-2). Pew Research Center.
- van Elteren, P. (1960). On the combination of independent two-sample tests of Wilcoxon. *Bulletin of the ISI* 37.
