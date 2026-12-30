"""Configuration dataclasses and safe declarative logic rules.

All rules use explicit comparison operators — never Python eval() or exec() —
so auditing untrusted config files cannot execute arbitrary code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SAFE_OPS: tuple[str, ...] = (
    "eq",
    "ne",
    "gt",
    "ge",
    "lt",
    "le",
    "in",
    "between",
    "not_null",
    "is_null",
)

# Common coded missing-value sentinels in official and household surveys.
# Note: 99 is intentionally excluded because it is a valid value for age/percent fields.
# 999 and 9999 count as codes only when they sit far above every other value in the column,
# so a household that really spent 9,999 is never treated as a refusal.
DEFAULT_SENTINELS: tuple[Any, ...] = (
    -99,
    -999,
    -9999,
    -88,
    -888,
    999,
    9999,
    "DK",
    "dk",
    "Don't know",
    "don't know",
    "Refused",
    "refused",
    "REFUSED",
    "NA",
    "N/A",
    "n/a",
    ".",
    "",
)


@dataclass(frozen=True)
class LogicRule:
    """A safe, declarative consistency or range rule evaluated on survey rows.

    Examples:
      - Simple range check:
          LogicRule(name="valid_age", column="age", op="between", value=(0, 115))
      - Cross-column comparison:
          LogicRule(name="child_younger", column="child_age", op="lt", compare_col="parent_age")
      - Conditional check:
          LogicRule(
              name="infant_not_employed",
              column="employed",
              op="eq",
              value=0,
              when_col="age",
              when_op="lt",
              when_value=5,
          )
    """

    name: str
    column: str
    op: str
    value: Any = None
    compare_col: str | None = None
    when_col: str | None = None
    when_op: str | None = None
    when_value: Any = None
    when_compare_col: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.op not in SAFE_OPS:
            raise ValueError(f"Unsupported rule op {self.op!r}. Allowed: {SAFE_OPS}")
        if self.when_op is not None and self.when_op not in SAFE_OPS:
            raise ValueError(f"Unsupported when_op {self.when_op!r}. Allowed: {SAFE_OPS}")
        if self.when_col is not None and self.when_op is None:
            raise ValueError("when_op is required whenever when_col is set.")
        if self.op == "between":
            if not (isinstance(self.value, (tuple, list)) and len(self.value) == 2):
                raise ValueError("op='between' requires a 2-element (low, high) tuple/list.")
        if self.op == "in" and not isinstance(self.value, (tuple, list, set, frozenset)):
            raise ValueError("op='in' requires a sequence or set of allowed values.")
        if self.compare_col is not None and self.op in ("in", "between", "not_null", "is_null"):
            raise ValueError(f"compare_col is not valid with op={self.op!r}.")


@dataclass
class SurveyConfig:
    """Column mappings and statistical guardrail thresholds for SurveyAuditor."""

    id_col: str | None = None
    household_col: str | None = None
    age_col: str | None = None
    weight_col: str | None = None
    strata_col: str | None = None
    psu_col: str | None = None
    enumerator_col: str | None = None
    duration_col: str | None = None
    start_time_col: str | None = None
    end_time_col: str | None = None
    benford_cols: list[str] = field(default_factory=list)
    battery_cols: list[str] = field(default_factory=list)
    numeric_audit_cols: list[str] = field(default_factory=list)
    outcome_col: str | None = None
    rules: list[LogicRule] = field(default_factory=list)
    sentinels: tuple[Any, ...] = DEFAULT_SENTINELS
    # Statistical guardrails
    whipple_age_range: tuple[int, int] = (23, 62)
    myers_start_age: int = 10
    myers_decades: int = 7
    min_age_sample: int = 100
    min_enumerator_n: int = 15
    min_duration_minutes: float | None = None
    near_duplicate_share: float = 0.85
    fdr_alpha: float = 0.05
    benford_min_n: int = 100
    benford_min_log10_span: float = 2.0
    random_state: int = 42

    def __post_init__(self) -> None:
        lo, hi = self.whipple_age_range
        if lo < 0 or hi <= lo or (hi - lo + 1) % 5 != 0:
            raise ValueError(
                f"whipple_age_range={self.whipple_age_range} must be valid "
                "and span a multiple of 5 years."
            )
        if self.myers_decades < 1 or self.myers_start_age < 0:
            raise ValueError("myers_start_age must be >= 0 and myers_decades >= 1.")
        if not (0.0 < self.fdr_alpha < 1.0):
            raise ValueError(f"fdr_alpha must be in (0, 1), got {self.fdr_alpha}.")
        if self.min_enumerator_n < 2:
            raise ValueError("min_enumerator_n must be >= 2.")
        if self.benford_min_n < 20:
            raise ValueError("benford_min_n must be >= 20.")
