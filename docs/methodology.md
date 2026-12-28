# `surveyaudit` Methodology & Mathematical Reference

This document records the exact statistical definitions, assumptions, guardrails, and known limitations implemented in `surveyaudit v0.1.0`.

---

## 1. Demographic Age Heaping (`age.py`)

### Whipple's Index
Evaluated over the standard adult band $x \in [23, 62]$ inclusive (40 years; configurable as long as the span length is divisible by 5):

$$W = 5 \cdot \frac{\sum_{x \in [23,62],\, x \bmod 5 = 0} P_x}{\sum_{x=23}^{62} P_x} \times 100$$

- **Scale:** `100` (no preference for 0/5) to `500` (every person ends in 0 or 5).
- **Analytical invariance:** Equals **exactly `100.0`** on any uniform or linearly declining population $P_x = A - Bx$ (both numerator and denominator share mean age `42.5`).
- **Thresholds:** `< 95` Avoidance of 0/5 (Atypical) | `95–104.9` Highly Accurate | `105–109.9` Fairly Accurate | `110–124.9` Approximate | `125–174.9` Rough | `>= 175` Very Rough.

### Myers' Blended Index
Shryock–Siegel standard over `start_age=10`, `n_decades=7` (ages `10–89` inclusive):
- $S_d^{(1)} = \sum_{k=0}^{6} P_{10 + 10k + d}$ (ages `10–79`)
- $S_d^{(2)} = \sum_{k=1}^{7} P_{20 + 10(k-1) + d}$ (ages `20–89`)
- $BS_d = (d + 1)\,S_d^{(1)} + (9 - d)\,S_d^{(2)}$
- $T_d = 100 \cdot BS_d / \sum_{j=0}^{9} BS_j$
- $M = \frac{1}{2} \sum_{d=0}^{9} |T_d - 10| \in [0, 90]$

- **Analytical invariance:** Equals **exactly `0.0`** on any linearly declining population (every digit shares weighted mean age `49.0`) and **`90.0`** when all observations share one terminal digit.
- **Scale note:** Reported on the standard `0–90` half-sum scale (some texts report $2M \in [0, 180]$).

---

## 2. Survey Weighting Health (`weights.py`)

For strictly positive finite weights $w_1, \dots, w_n$, normalize by $u_i = w_i / \bar{w}$ (implemented via `max(w)` pre-scaling to prevent overflow):

$$\text{DEFF}_w = \frac{1}{n}\sum_{i=1}^{n} u_i^2 = 1 + \text{CV}_{\text{pop}}^2(w), \qquad n_{\text{eff}} = \frac{n}{\text{DEFF}_w}$$

- **Scope caveat:** $\text{DEFF}_w$ measures **unequal-weighting variance inflation only**. When `psu_col` and numeric `outcome_col` are supplied, we separately estimate unbalanced one-way ANOVA $\text{ICC}(1)$ ($\hat{\rho}$) with effective cluster size $m_0 = \frac{1}{k-1}(N - \sum m_j^2 / N)$ and approximate cluster design effect $\text{DEFF}_c \approx 1 + (m_0 - 1)\hat{\rho}_{\text{clip}}$.
- **Concentration metrics:** Gini coefficient (overflow-safe `max`-scaled), top-1% / top-5% weight mass shares, $\max/\min$, $\max/\text{median}$, and optional stratum-level breakdown.

---

## 3. Guardrailed Benford's Law (`benford.py`)

Expected first-digit probabilities for $d \in \{1,\dots,9\}$: $p_d = \log_{10}(1 + 1/d)$.

- **Digit extraction:** Exact `decimal.Decimal` normalization avoids IEEE 754 `log10(1000.0)` rounding errors.
- **Mandatory suitability gates** (failing columns return `SKIPPED_UNSUITABLE`):
  1. Positive finite share $\ge 80\%$ (zeros and negatives counted separately).
  2. $n_{\text{pos}} \ge 100$ (warning below `500`).
  3. Dynamic range $\log_{10}(\max / \min) \ge 2.0$ (warning below `3.0`).
  4. At least `20` distinct positive values.
  5. Top-1 value concentration $\le 25\%$ (blocks fixed stipends/flat fees).
  6. Name-pattern filter blocking IDs, ages, dates, Likert/ratings, codes, and phone/zip fields.
- **Conformity:** Nigrini's First-Digit MAD $= \frac{1}{9}\sum_{d=1}^{9} |AP_d - EP_d|$ (`<= 0.006` Close | `<= 0.012` Acceptable | `<= 0.015` Marginally Acceptable | `> 0.015` Non-Conformity). Pearson $\chi^2$ is also reported with an explicit warning that it over-rejects trivial differences when $n > 1{,}000$.

---

## 4. Missingness & Leak-Free MAR Check (`missingness.py`)

- Separately counts `NaN` values and coded missing-value sentinels (`-99`, `-999`, `-9999`, `-88`, `-888`, `999`, `9999`, `"DK"`, `"Don't know"`, `"Refused"`, `"NA"`, `"N/A"`, `"."`, `""`). Note `99` is excluded by default to protect real 99-year-old ages.
- **MCAR vs. MAR test:** For columns with $5\% \le \text{miss\_rate} \le 95\%$ and at least 20 missing and 20 observed rows, predicts `is_missing` from all *other* columns (excluding the target column itself and `id_col`) using `Pipeline([SimpleImputer, StandardScaler/OneHotEncoder, LogisticRegression])` inside `StratifiedKFold(5)`.
- **Limitation:** Out-of-fold CV ROC-AUC $\ge 0.65$ indicates evidence against **MCAR** (likely MAR/systematic). No observational test can rule out **MNAR** (missingness caused by the unobserved value itself).

---

## 5. High-Frequency Checks (`hfc.py`)

- **Duplicates & clones:** Exact duplicate IDs (`keep=False`) plus $O(n)$ canonicalized row hashing (`pandas.util.hash_pandas_object`) excluding ID, timing, weight, and enumerator columns.
- **Duration:** Numeric column or `(start_time, end_time)` delta; flags zero/negative durations, speeders (`min_duration_minutes`, `M_i < -3.5`, or `< 25%` of median), and long outliers (`M_i > 3.5`), safely handling `MAD == 0`.
- **Straightlining:** Rows answering $\ge 3$ battery items with identical responses (`nunique == 1`).
- **Safe `LogicRule` engine:** Vectorized operator dispatch (`eq`, `ne`, `gt`, `ge`, `lt`, `le`, `in`, `between`, `not_null`, `is_null`) with optional `when` and `compare_col` clauses. Zero `eval()` / `exec()`.
- **Outliers:** Masks coded sentinels first; applies `log10` transform on strictly positive, wide-range (`max/min >= 100`), right-skewed (`skew > 1.0`) columns before computing Tukey `1.5×IQR` fences and Iglewicz–Hoaglin Modified Z-scores ($M_i = 0.6745(x_i - \tilde{x})/\text{MAD}$).

---

## 6. Enumerator Anomalies (`enumerator.py`)

- Excludes enumerators with $n < 15$ (default) from hypothesis tests while still listing them in the workload summary.
- Binary quality rates (DK/Refusal, duplicate fingerprint, straightlining): two-sided **Fisher's exact** (if any expected cell `< 5`) or **Pearson $\chi^2$**.
- Continuous metrics (duration, outcome): two-sided **Mann–Whitney U** + **Hedges' $g$** effect size (`|g| >= 0.35` practicality filter).
- **Multiple testing:** **Benjamini–Hochberg (BH) FDR** step-up adjustment ($q_{(i)} = \min_{j \ge i} \min(1, \frac{m}{j}p_{(j)})$) across all executed tests.
- **Area confounding check:** When `strata_col` is provided, globally significant flags are re-tested *within the strata where that enumerator worked* to avoid blaming enumerators for legitimate district differences.

---

## 7. Scorecard & Known Limitations

- Active check scores are combined using re-normalized weights (`missingness` 16, `duplicates` 14, `logic_rules` 14, `enumerator_anomalies` 12, `age_heaping` 10, `survey_weights` 10, `interview_duration` 10, `straightlining` 6, `benford_digit_test` 4, `numeric_outliers` 4). Skipped/unsuitable checks are excluded from the denominator.
- **Known limitations:**
  1. Single-file tabular focus in v0.1 (no multi-table household-roster/member cross-file joins yet).
  2. First-digit Benford only (second-digit and last-two-digit rounding tests are natural v0.2 additions).
  3. Enumerator flags cannot detect sophisticated collusion that mimics peer distributions on every metric.
  4. Observational MAR test cannot detect MNAR.
  5. Scorecard thresholds are sensible defaults — domain experts should calibrate cutoffs to their specific survey protocol.

---

## References
1. United Nations (1955). *Manuals on Methods of Estimating Population, Manual II: Methods of Appraisal of Quality of Basic Data for Population Estimates.*
2. Shryock, H. S., & Siegel, J. S. (1976). *The Methods and Materials of Demography.* Academic Press.
3. Kish, L. (1965). *Survey Sampling.* Wiley.
4. Nigrini, M. J. (2012). *Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection.* Wiley.
5. Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300.
6. Iglewicz, B., & Hoaglin, D. C. (1993). *How to Detect and Handle Outliers.* ASQC.
7. Donner, A., & Klar, N. (2000). *Design and Analysis of Cluster Randomization Trials.* Arnold.
