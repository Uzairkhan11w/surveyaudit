"""Structured result container shared across all surveyaudit checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

CheckStatus = Literal["PASS", "WARNING", "FAIL", "SKIPPED", "SKIPPED_UNSUITABLE"]

APPLICABLE_STATUSES: tuple[str, ...] = ("PASS", "WARNING", "FAIL")


@dataclass
class CheckResult:
    """Result of one statistical quality check.

    Attributes:
        name: Short machine-readable check name (e.g., "age_heaping").
        category: Group label for the scorecard and report sections.
        status: PASS, WARNING, FAIL, SKIPPED, or SKIPPED_UNSUITABLE.
        score: Quality score in [0, 100], or None when skipped (so skipped
            checks never penalize the overall survey scorecard).
        summary: One plain-English sentence explaining what was found.
        metrics: Flat dictionary of key numeric and string metrics.
        tables: Named tabular breakdowns (list of row dicts) for reports/UI.
        flagged_indices: DataFrame index labels of rows needing supervisor review.
        notes: Statistical caveats, assumptions, and guardrail explanations.
    """

    name: str
    category: str
    status: CheckStatus
    score: float | None
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    flagged_indices: list[Any] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def is_applicable(self) -> bool:
        """Return True if this check produced an active score (not skipped)."""
        return self.status in APPLICABLE_STATUSES and self.score is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize cleanly to JSON-compatible primitives."""
        return {
            "name": self.name,
            "category": self.category,
            "status": self.status,
            "score": None if self.score is None else round(float(self.score), 2),
            "summary": self.summary,
            "metrics": self.metrics,
            "tables": self.tables,
            "n_flagged": len(self.flagged_indices),
            "flagged_indices": [str(i) for i in self.flagged_indices],
            "notes": self.notes,
        }
