"""Unified SurveyAuditor orchestrator, transparent scorecard, and YAML config loader."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from surveyaudit.age import audit_age
from surveyaudit.benford import audit_benford
from surveyaudit.config import LogicRule, SurveyConfig
from surveyaudit.enumerator import audit_enumerators
from surveyaudit.hfc import hfc_checks
from surveyaudit.missingness import audit_missingness
from surveyaudit.results import CheckResult
from surveyaudit.weights import audit_weights

# Transparent scorecard weights (re-normalized over applicable checks only!)
DEFAULT_SCORECARD_WEIGHTS: dict[str, float] = {
    "missingness": 16.0,
    "duplicates": 14.0,
    "logic_rules": 14.0,
    "enumerator_anomalies": 12.0,
    "age_heaping": 10.0,
    "survey_weights": 10.0,
    "interview_duration": 10.0,
    "straightlining": 6.0,
    "benford_digit_test": 4.0,
    "numeric_outliers": 4.0,
}


def _score_to_grade(score: float) -> str:
    if score >= 90.0:
        return "A"
    if score >= 78.0:
        return "B"
    if score >= 65.0:
        return "C"
    if score >= 50.0:
        return "D"
    return "F"


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection while keeping numeric strings intact."""
    if not isinstance(value, str):
        return value
    if value.startswith(("=", "+", "@", "\t", "\r")):
        return "'" + value
    # Guard negative formulas like "-1+1" or "-CMD|..." while preserving plain numbers like "-99"
    if value.startswith("-"):
        try:
            float(value)
        except ValueError:
            return "'" + value
    return value


@dataclass
class AuditReport:
    """Complete output of a SurveyAuditor run with multi-format exporters."""

    dataset_name: str
    n_rows: int
    n_cols: int
    overall_score: float
    overall_grade: str
    overall_status: str
    results: list[CheckResult]
    weights_used: dict[str, float] = field(default_factory=dict)
    _source_df: pd.DataFrame | None = field(default=None, repr=False)
    _id_col: str | None = field(default=None, repr=False)
    _config: SurveyConfig | None = field(default=None, repr=False)

    def get_result(self, name: str) -> CheckResult | None:
        """Look up a single CheckResult by name."""
        for r in self.results:
            if r.name == name:
                return r
        return None

    def flagged_records(self) -> pd.DataFrame:
        """Return a DataFrame of all rows flagged by at least one check with reasons."""
        if self._source_df is None:
            return pd.DataFrame(columns=["audit_row_index", "n_flags", "flag_reasons"])

        reasons_by_idx: dict[Any, list[str]] = {}
        for res in self.results:
            for idx in res.flagged_indices:
                if idx in self._source_df.index:
                    reasons_by_idx.setdefault(idx, []).append(res.name)

        if not reasons_by_idx:
            base_cols = ["audit_row_index", "n_flags", "flag_reasons"]
            if self._id_col and self._id_col in self._source_df.columns:
                base_cols.insert(1, self._id_col)
            return pd.DataFrame(columns=base_cols)

        ordered_idx = list(self._source_df.index[self._source_df.index.isin(reasons_by_idx)])
        subset = self._source_df.loc[ordered_idx].copy()
        subset.insert(0, "audit_row_index", ordered_idx)
        subset.insert(1, "n_flags", [len(reasons_by_idx[i]) for i in ordered_idx])
        subset.insert(
            2,
            "flag_reasons",
            [", ".join(sorted(set(reasons_by_idx[i]))) for i in ordered_idx],
        )
        return subset.sort_values("n_flags", ascending=False).reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete audit report to a JSON-compatible dict."""
        return {
            "dataset_name": self.dataset_name,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "overall_score": round(self.overall_score, 2),
            "overall_grade": self.overall_grade,
            "overall_status": self.overall_status,
            "scorecard_weights": self.weights_used,
            "disclaimer": (
                "Statistical review flags are diagnostic indicators — NOT proof of fraud "
                "or intentional misconduct. Always corroborate with field supervision."
            ),
            "checks": [r.to_dict() for r in self.results],
        }

    def to_json(self, path: str | Path) -> Path:
        from surveyaudit.report import render_json

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_json(self), encoding="utf-8")
        return out

    def to_markdown(self, path: str | Path) -> Path:
        from surveyaudit.report import render_markdown

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(self), encoding="utf-8")
        return out

    def to_html(self, path: str | Path, list_rows: bool = True) -> Path:
        """Write the report as one HTML file. Use `list_rows=False` for a public page."""
        from surveyaudit.report import render_html

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_html(self, list_rows), encoding="utf-8")
        return out

    def flagged_csv(self) -> str:
        """Return the flagged rows as CSV text, safe to open in a spreadsheet."""
        flagged = self.flagged_records().copy()
        for col in flagged.columns:
            if not pd.api.types.is_numeric_dtype(flagged[col]):
                flagged[col] = flagged[col].map(_sanitize_csv_cell)
        return flagged.to_csv(index=False)

    def to_flagged_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.flagged_csv(), encoding="utf-8-sig", newline="")
        return out


class SurveyAuditor:
    """Orchestrates all survey quality checks without mutating the input DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        config: SurveyConfig | None = None,
        dataset_name: str = "Survey Dataset",
        scorecard_weights: dict[str, float] | None = None,
    ) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
        # Defensive copy prevents any accidental mutation of the caller's DataFrame.
        self.df = df.copy(deep=True)
        self.config = config if config is not None else SurveyConfig()
        self.dataset_name = dataset_name
        self.scorecard_weights = dict(
            scorecard_weights if scorecard_weights is not None else DEFAULT_SCORECARD_WEIGHTS
        )

    def run(self, only: set[str] | None = None) -> AuditReport:
        """Run every configured check, or just those named in `only`."""
        cfg, df = self.config, self.df

        def skipped(name: str, category: str, what: str) -> CheckResult:
            return CheckResult(name, category, "SKIPPED", None, f"No {what} column was given.")

        checks: dict[str, Callable[[], CheckResult]] = {
            "missingness": lambda: audit_missingness(
                df, id_col=cfg.id_col, sentinels=cfg.sentinels, random_state=cfg.random_state
            ),
            "age_heaping": lambda: (
                audit_age(
                    df,
                    age_col=cfg.age_col,
                    whipple_age_range=cfg.whipple_age_range,
                    myers_start_age=cfg.myers_start_age,
                    myers_decades=cfg.myers_decades,
                    min_age_sample=cfg.min_age_sample,
                    weight_col=cfg.weight_col,
                    psu_col=cfg.psu_col,
                )
                if cfg.age_col
                else skipped("age_heaping", "Demographic Quality", "age")
            ),
            "survey_weights": lambda: (
                audit_weights(
                    df,
                    weight_col=cfg.weight_col,
                    strata_col=cfg.strata_col,
                    psu_col=cfg.psu_col,
                    outcome_col=cfg.outcome_col,
                    household_col=cfg.household_col,
                    sentinels=cfg.sentinels,
                )
                if cfg.weight_col
                else skipped("survey_weights", "Sampling Weights", "sampling weight")
            ),
            "benford_digit_test": lambda: audit_benford(
                df,
                benford_cols=cfg.benford_cols,
                min_n=cfg.benford_min_n,
                min_log10_span=cfg.benford_min_log10_span,
            ),
            **hfc_checks(df, cfg),
            "enumerator_anomalies": lambda: (
                audit_enumerators(
                    df,
                    enumerator_col=cfg.enumerator_col,
                    id_col=cfg.id_col,
                    strata_col=cfg.strata_col,
                    duration_col=cfg.duration_col,
                    outcome_col=cfg.outcome_col,
                    battery_cols=cfg.battery_cols,
                    sentinels=cfg.sentinels,
                    min_enumerator_n=cfg.min_enumerator_n,
                    fdr_alpha=cfg.fdr_alpha,
                    psu_col=cfg.psu_col,
                    exclude_from_fingerprint={
                        c
                        for c in (cfg.weight_col, cfg.start_time_col, cfg.end_time_col)
                        if c is not None
                    },
                )
                if cfg.enumerator_col
                else skipped("enumerator_anomalies", "Enumerator & Field Checks", "interviewer")
            ),
        }
        results = [check() for name, check in checks.items() if only is None or name in only]

        # Re-normalize scorecard weights across active (non-skipped) checks only.
        active = [r for r in results if r.is_applicable]
        if active:
            raw_w = {r.name: float(self.scorecard_weights.get(r.name, 5.0)) for r in active}
            total_w = sum(raw_w.values())
            norm_w = {k: round(v / total_w, 4) for k, v in raw_w.items()}
            overall_score = sum(
                float(r.score) * (raw_w[r.name] / total_w) for r in active if r.score is not None
            )
        else:
            norm_w = {}
            overall_score = 0.0

        overall_score = round(overall_score, 2)
        grade = _score_to_grade(overall_score)
        statuses = {r.status for r in active}
        if "FAIL" in statuses or overall_score < 65.0:
            overall_status = "FAIL"
        elif "WARNING" in statuses or overall_score < 85.0:
            overall_status = "WARNING"
        else:
            overall_status = "PASS"

        return AuditReport(
            dataset_name=self.dataset_name,
            n_rows=int(len(self.df)),
            n_cols=int(len(self.df.columns)),
            overall_score=overall_score,
            overall_grade=grade,
            overall_status=overall_status,
            results=results,
            weights_used=norm_w,
            _source_df=self.df,
            _id_col=cfg.id_col,
            _config=cfg,
        )


def _rating_block(df: pd.DataFrame, names: dict[Any, str]) -> list[str]:
    """Find the largest set of numbered questions (q1, q2, ...) sharing one short scale."""
    blocks: dict[str, list[Any]] = {}
    for c, name in names.items():
        stem = re.sub(r"_?\d+_?[a-z]?$", "", name)
        if stem == name or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        answers = df[c].dropna()
        if 3 <= answers.nunique() <= 11 and answers.between(0, 10).all():
            blocks.setdefault(stem, []).append(c)
    best = max(blocks.values(), key=len, default=[])
    return [str(c) for c in best] if len(best) >= 3 else []


def suggest_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Guess SurveyConfig column mappings from a DataFrame's headers and contents."""
    names = {c: re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_") for c in df.columns}

    def _numeric(c: Any) -> bool:
        return bool(pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5)

    def _find(*patterns: str, numeric: bool = False) -> str | None:
        for pattern in patterns:
            for c, name in names.items():
                if re.search(pattern, name) and (not numeric or _numeric(c)):
                    return str(c)
        return None

    household_col = _find(r"^(household|hh)_?(id|no|number|key)$", r"^hhid$")
    id_col = _find(
        r"(interview|resp|respondent|record|person|member|submission|instance|case)_?id$",
        r"^(id|uuid|key|_id)$",
    )
    if id_col is None:
        id_col, household_col = household_col, None
    weight_col = _find(r"(^|_)(weight|weights|wt|wgt|pweight|multiplier)(_|$)", numeric=True)
    age_col = _find(r"^age(_|$)(?!group|cat)", r"(resp|respondent)_age$", numeric=True)
    duration_col = _find(
        r"duration|elapsed|time_taken|interview_len|survey_time|(^|_)minutes(_|$)", numeric=True
    )
    strata_col = _find(r"(^|_)strat(um|a)(_|$)", r"district", r"(^|_)(state|region|zone)(_|$)")
    psu_col = _find(r"(^|_)(psu|fsu|ea|cluster)(_|$)", r"village|ward")
    taken = {id_col, household_col, weight_col, duration_col, age_col, strata_col, psu_col}
    not_a_quantity = r"weight|(^|_)(id|code|no|psu|fsu|unit|year|month|date|phone|pin|lat|lon)(_|$)"
    money = r"expenditure|income|expense|cost|revenue|spend|output|asset|turnover|receipt|amount"
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return {
        "id_col": id_col,
        "household_col": household_col,
        "age_col": age_col,
        "weight_col": weight_col,
        "strata_col": strata_col,
        "psu_col": psu_col,
        "enumerator_col": _find(r"enumerator|interviewer|surveyor|investigator|(^|_)enum(_|$)"),
        "duration_col": duration_col,
        "outcome_col": _find(
            r"expenditure|consumption", r"income|earning|wage|spend", numeric=True
        ),
        "benford_cols": [str(c) for c in numeric_cols if re.search(money, names[c])],
        "battery_cols": _rating_block(df, names),
        "numeric_audit_cols": [
            str(c)
            for c in numeric_cols
            if str(c) not in taken
            and not re.search(not_a_quantity, names[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and df[c].nunique(dropna=True) >= 15
        ][:6],
    }


def load_config_yaml(path: str | Path) -> SurveyConfig:
    """Safely load a SurveyConfig from YAML using yaml.safe_load() only."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load YAML configs. Install with: pip install 'surveyaudit[yaml]'"
        ) from exc

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("YAML config root must be a mapping (key: value).")

    data = dict(raw)
    rules_raw = data.pop("rules", []) or []
    rules = [LogicRule(**r) for r in rules_raw]
    if "whipple_age_range" in data:
        data["whipple_age_range"] = tuple(data["whipple_age_range"])
    if "sentinels" in data:
        data["sentinels"] = tuple(data["sentinels"])
    return SurveyConfig(**data, rules=rules)
