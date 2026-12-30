"""Say what each mistake is, where it is and what to do, in everyday words.

The checks return statistics. This module turns them into something a person who has never
taken a statistics course can follow: the actual interview, with the wrong answer marked.

`explain(report)` returns one Mistake per kind of problem. With `answers=False` nothing that
a single respondent said is included, so the result can be put in a report that gets shared.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

from surveyaudit.config import SurveyConfig
from surveyaudit.hfc import (
    _canonicalize_for_fingerprint,
    _eval_predicate,
    exact_copy_mask,
    straightlining_mask,
)
from surveyaudit.missingness import sentinel_mask

if TYPE_CHECKING:
    from surveyaudit.auditor import AuditReport

RAISED = ("FAIL", "WARNING")


@dataclass
class Mistake:
    """One kind of problem. `rows` maps a row position to the reason it is listed."""

    id: str
    check: str
    title: str
    about: str
    fix: str
    level: str = "WARNING"
    rows: dict[int, str] = field(default_factory=dict)
    area: np.ndarray | None = None  # rows a survey-wide pattern concerns, none of them proven
    overall: list[dict[str, Any]] = field(default_factory=list)  # safe to share
    make: Callable[[int], dict[str, Any]] | None = None  # one row's example, holds answers
    summary: dict[str, Any] | None = None  # shown in place of the rows when they are private
    order: list[int] | None = None

    @property
    def pattern(self) -> bool:
        return not self.rows

    def positions(self) -> np.ndarray:
        if self.rows:
            return np.fromiter(self.rows, dtype=np.int64, count=len(self.rows))
        return self.area if self.area is not None else np.empty(0, dtype=np.int64)

    def examples(self, answers: bool, limit: int) -> list[dict[str, Any]]:
        out = list(self.overall)
        if not answers and self.summary:
            out.append(self.summary)
        if answers and self.make:
            out += [self.make(p) for p in (self.order or list(self.rows))[:limit]]
        return out


def show(value: Any) -> str:
    """Write a cell the way a person would."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "(blank)"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if not np.isfinite(v):
            return str(v)
        text = f"{v:,.2f}".rstrip("0").rstrip(".") if v % 1 else f"{v:,.0f}"
        return text.replace(",", "") if abs(v) < 10_000 else text
    return str(value).strip()[:60] or "(blank)"


def _listed(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])}, and {parts[-1]}"


def _times(ratio: float) -> str:
    return f"{ratio:.0f}" if ratio >= 3 else f"{ratio:.1f}"


class _Explainer:
    def __init__(self, report: AuditReport) -> None:
        source = report._source_df
        assert source is not None
        self.report = report
        self.cfg: SurveyConfig = report._config or SurveyConfig(id_col=report._id_col)
        self.labels = source.index
        self.plain_index = isinstance(source.index, pd.RangeIndex) and source.index.start == 0
        self.df = source.reset_index(drop=True)
        self.one, self.many = (
            ("person", "people") if self.cfg.household_col else ("interview", "interviews")
        )

    # ---- small helpers ----
    def result(self, name: str) -> Any:
        r = self.report.get_result(name)
        return r if r is not None and r.status in RAISED else None

    def at(self, labels: list[Any]) -> np.ndarray:
        return np.flatnonzero(self.labels.isin(pd.Index(labels))) if len(labels) else np.array([])

    def line(self, pos: int) -> Any:
        """The row number a spreadsheet shows: headings take row 1."""
        return int(pos) + 2 if self.plain_index else show(self.labels[pos])

    def cell(self, pos: int, col: str) -> Any:
        return self.df[col].iloc[pos]

    def name(self, pos: int) -> str:
        c = self.cfg.id_col
        if c and c in self.df.columns and pd.notna(self.cell(pos, c)):
            return show(self.cell(pos, c))
        return f"Row {self.line(pos)}"

    def where(self, *rows: int) -> list[list[str]]:
        out = [["Row in Excel" if len(rows) == 1 else "Rows in Excel", self._both(rows, self.line)]]
        for title, col in (
            ("Interviewer", self.cfg.enumerator_col),
            ("Place", self.cfg.psu_col or self.cfg.strata_col),
        ):
            if col and col in self.df.columns:
                out.append([title, self._both(rows, lambda p, c=col: show(self.cell(p, c)))])
        return out

    @staticmethod
    def _both(rows: tuple[int, ...], read: Callable[[int], Any]) -> str:
        return " and ".join(dict.fromkeys(str(read(p)) for p in rows))

    def form(self, pos: int, marked: list[str], extra: list[str] | None = None) -> dict[str, Any]:
        """One interview as a filled-in form, with the wrong answers marked."""
        fields = [
            {"name": str(c), "values": [show(self.cell(pos, c))], "mark": "bad"} for c in marked
        ]
        fields += [
            {"name": str(c), "values": [show(self.cell(pos, c))]}
            for c in (extra or [])
            if c and c in self.df.columns and c not in marked
        ]
        return {"heads": [self.name(pos)], "fields": fields}

    # ---- one method per kind of mistake ----
    def interviewer(self) -> list[Mistake]:
        r, col = self.result("enumerator_anomalies"), self.cfg.enumerator_col
        flags = r.tables.get("enumerator_flags") if r else None
        if not flags or not col:
            return []
        m = Mistake(
            "interviewer",
            "enumerator_anomalies",
            "Unusual interviewer",
            "One interviewer’s results look nothing like those of colleagues in the same places.",
            "Phone or re-visit a few of these homes before saying anything. There may be an "
            "honest reason, such as a very different village.",
            r.status,
        )
        who = self.df[col].astype(str)
        for name in dict.fromkeys(str(f["enumerator"]) for f in flags):
            rows = np.flatnonzero(who == name)
            m.rows.update({int(p): f"Done by {name}, whose work looks unusual" for p in rows})
            pairs, say = [], []
            own = [f for f in flags if str(f["enumerator"]) == name]
            for f in sorted(own, key=lambda f: f["metric"] != "duration"):
                a, b, kind = float(f["enum_value"]), float(f["peer_value"]), f["metric"]
                if kind == "duration":
                    title, unit = "Time spent on an interview", " minutes"
                    say.append("they finish much faster" if a < b else "they take much longer")
                elif kind == "outcome":
                    title, unit = f"Typical “{self.cfg.outcome_col}”", ""
                    say.append(f"their “{self.cfg.outcome_col}” numbers are unusual")
                else:
                    title = {
                        "dk_refusal_rate": "Interviews with “don’t know” or a refusal",
                        "duplicate_fp_rate": "Interviews that match another one",
                        "straightline_rate": "Same answer to every rating question",
                    }.get(kind, kind.replace("_", " "))
                    unit = " in 100"
                    more = "far more" if a > b else "far fewer"
                    say.append(
                        {
                            "dk_refusal_rate": f"{more} people give them no answer",
                            "duplicate_fp_rate": f"{more} of their interviews match another one",
                            "straightline_rate": f"{more} people repeat one answer",
                        }.get(kind, "their answers are unusual")
                    )
                pairs.append(
                    {
                        "title": title,
                        "bars": [
                            {"label": name, "value": a, "text": f"{a:,.0f}{unit}", "hot": True},
                            {"label": "Others", "value": b, "text": f"{b:,.0f}{unit}"},
                        ],
                    }
                )
            m.overall.append(
                {
                    "title": f"{name} works differently from everyone else",
                    "say": f"Compared with others in the same places, {_listed(say)}.",
                    "charts": pairs[:2],
                    "where": [["Where", f"All {len(rows):,} interviews done by {name}"]],
                    "rows": [int(p) for p in rows[:1]] if len(rows) == 1 else [],
                    "group": name,
                }
            )
        return [m]

    def copies(self) -> list[Mistake]:
        r = self.result("duplicates")
        if not r:
            return []
        df, cfg = self.df, self.cfg
        flagged = set(self.at(r.flagged_indices).tolist())
        skip = {
            c
            for c in (
                cfg.id_col, cfg.enumerator_col, cfg.duration_col, cfg.start_time_col,
                cfg.end_time_col, cfg.weight_col, cfg.household_col,
            )
            if c
        }  # fmt: skip
        cols = [c for c in df.columns if c not in skip]
        some = _canonicalize_for_fingerprint(df.iloc[sorted(flagged)][cols])
        partner: dict[int, tuple[int, str]] = {}

        def pair_up(groups: Any, kind: str) -> None:
            for members in groups:
                members = [int(p) for p in members if int(p) in flagged]
                for p in members[1:]:
                    partner.setdefault(p, (members[0], kind))
                if len(members) > 1:
                    partner.setdefault(members[0], (members[1], kind))

        exact, _ = exact_copy_mask(df, skip)
        same = some[exact.iloc[sorted(flagged)].to_numpy()]
        if len(same):
            pair_up(same.groupby(hash_pandas_object(same, index=False)).groups.values(), "same")
        near = r.tables.get("near_copy_pairs", [])
        pair_up([self.at([q["row_a"], q["row_b"]]) for q in near], "near")
        if cfg.id_col and cfg.id_col in df.columns:
            ids = df[cfg.id_col].iloc[sorted(flagged)].dropna().astype(str).str.strip().str.lower()
            pair_up((g for g in ids.groupby(ids).groups.values() if len(g) > 1), "id")

        places = {cfg.strata_col, cfg.psu_col}
        rare = {c: df[c].map(df[c].value_counts(normalize=True)) for c in cols}

        def compare(pos: int, other: int) -> tuple[list[str], list[str]]:
            a, b = some.loc[pos], some.loc[other]
            alike = [c for c in cols if a[c] == b[c] or (pd.isna(a[c]) and pd.isna(b[c]))]
            return alike, [c for c in cols if c not in alike]

        def make(pos: int) -> dict[str, Any]:
            if pos not in partner:
                return {
                    "title": "This interview matches another one",
                    "say": "Its answers or its ID appear more than once.",
                    "form": self.form(pos, [cfg.id_col] if cfg.id_col else [], cols[:4]),
                    "where": self.where(pos),
                    "rows": [pos],
                }
            other, kind = partner[pos]
            a, b = sorted((pos, other))
            alike, differ = compare(a, b)
            strong = sorted(
                (c for c in alike if pd.notna(self.cell(a, c)) and c not in places),
                key=lambda c: rare[c].iloc[a],
            )[: 3 if kind == "near" else 4]
            fields = [
                {
                    "name": str(c),
                    "values": [show(self.cell(a, c)), show(self.cell(b, c))],
                    "mark": None if kind == "id" else "bad",
                }
                for c in sorted(strong, key=cols.index)
            ]
            changed = [
                {"name": str(c), "values": [show(self.cell(a, c)), show(self.cell(b, c))]}
                for c in differ[:2]
            ]
            if kind == "same":
                title = "These two interviews are the same"
                say = f"All {len(cols)} answers match. One was probably copied from the other."
            elif kind == "near":
                title = "These two interviews are almost the same"
                say = (
                    f"{len(alike)} of {len(cols)} answers match. Someone may have copied an "
                    f"interview and changed “{differ[0]}”." if differ else ""
                )  # fmt: skip
            else:
                title = "Two interviews have the same ID"
                say = (
                    f"{self.name(a)} is on two rows. Their answers differ, so one has the wrong ID."
                    if differ
                    else f"{self.name(a)} was entered twice."
                )
                both = [show(self.cell(a, cfg.id_col)), show(self.cell(b, cfg.id_col))]
                fields = [{"name": str(cfg.id_col), "values": both, "mark": "bad"}]
                changed = changed or [
                    {"name": str(c), "values": [show(self.cell(a, c)), show(self.cell(b, c))]}
                    for c in strong[:3]
                ]
            heads = [self.name(a), self.name(b)]
            if heads[0] == heads[1]:
                heads = [f"Row {self.line(a)}", f"Row {self.line(b)}"]
            return {
                "title": title,
                "say": say,
                "form": {"heads": heads, "fields": fields + changed},
                "where": self.where(a, b),
                "rows": [a, b],
            }

        words = {"same": "Same answers as row", "near": "Nearly the same answers as row"}
        m = Mistake(
            "copies",
            "duplicates",
            "Copied interviews",
            "Two real families almost never give the same answers to every question.",
            "Find the paper form or recording for both. Keep the real one and delete the copy.",
            r.status,
            rows={
                p: f"{words.get(partner[p][1], 'Same ID as row')} {self.line(partner[p][0])}"
                if p in partner
                else "Matches another row"
                for p in sorted(flagged)
            },
            make=make,
        )
        # Show each pair once, and one of each kind first.
        seen: set[frozenset[int]] = set()
        pairs: dict[str, list[int]] = {"same": [], "near": [], "id": []}
        for p, (q, kind) in sorted(partner.items()):
            if frozenset((p, q)) not in seen:
                seen.add(frozenset((p, q)))
                pairs[kind].append(p)
        firsts = [v[0] for v in pairs.values() if v]
        m.order = firsts + [p for v in pairs.values() for p in v[1:]]
        return [m]

    def impossible(self) -> list[Mistake]:
        df, cfg = self.df, self.cfg
        rules, ages = self.result("logic_rules"), self.result("age_heaping")
        broken: dict[int, Any] = {}
        for rule in cfg.rules if rules else []:
            used = [rule.column, rule.compare_col, rule.when_col, rule.when_compare_col]
            if any(c and c not in df.columns for c in used):
                continue
            ok, applies = _eval_predicate(df, rule.column, rule.op, rule.value, rule.compare_col)
            if rule.when_col and rule.when_op:
                yes, known = _eval_predicate(
                    df, rule.when_col, rule.when_op, rule.when_value, rule.when_compare_col
                )
                applies = applies & yes & known
            for p in np.flatnonzero((applies & ~ok).to_numpy()):
                broken.setdefault(int(p), rule)
        if ages:
            for p in self.at(ages.flagged_indices):
                if int(p) not in broken or not broken[int(p)].compare_col:
                    broken[int(p)] = None
        if not broken:
            return []

        def parts(pos: int) -> tuple[str, str, list[str]]:
            rule = broken[pos]
            if rule is None:
                v = self.cell(pos, str(cfg.age_col))
                n = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
                if pd.isna(n):
                    return "This age is not a number", f"It says “{show(v)}”.", [str(cfg.age_col)]
                title = (
                    "Nobody has an age below zero" if n < 0 else f"Nobody is {show(n)} years old"
                )
                return title, "The number was probably typed wrongly.", [str(cfg.age_col)]
            used = [c for c in (rule.column, rule.compare_col, rule.when_col) if c]
            used = list(dict.fromkeys(used))
            said = [f"“{c}” is {show(self.cell(pos, c))}" for c in used]
            rest = f" {rule.description.rstrip('.')}." if rule.description else ""
            if len(used) > 1:
                return (
                    "These answers cannot both be true",
                    f"{', but '.join(said[:2])}.{rest}",
                    used,
                )
            return "This answer cannot be true", f"{said[0]}.{rest}", used

        def make(pos: int) -> dict[str, Any]:
            title, say, used = parts(pos)
            return {
                "title": title,
                "say": say,
                "form": self.form(pos, used),
                "where": self.where(pos),
                "rows": [pos],
            }

        level = "FAIL" if rules and rules.status == "FAIL" else "WARNING"
        kinds: dict[str, list[int]] = {}
        for p in sorted(broken):
            kinds.setdefault(parts(p)[0], []).append(p)
        firsts = [v[0] for v in sorted(kinds.values(), key=len, reverse=True)]
        return [
            Mistake(
                "impossible",
                "logic_rules" if rules else "age_heaping",
                "Impossible answers",
                "Some answers cannot be true, such as a child older than their own parent.",
                "Look at the original form and type the right answer. If you cannot tell which "
                "answer is wrong, leave the cell blank.",
                level,
                rows={p: parts(p)[1] if broken[p] else parts(p)[0] for p in sorted(broken)},
                make=make,
                order=firsts + [p for p in sorted(broken) if p not in firsts],
            )
        ]

    def rushed(self) -> list[Mistake]:
        r, col = self.result("interview_duration"), self.cfg.duration_col
        if not r or not col or col not in self.df.columns:
            return []
        took = pd.to_numeric(self.df[col], errors="coerce")
        usual = float(r.metrics.get("median_duration") or 0)
        rows = [int(p) for p in self.at(r.flagged_indices)]
        if not rows:
            return []

        def make(pos: int) -> dict[str, Any]:
            v = float(took.iloc[pos])
            out = {"where": self.where(pos), "rows": [pos]}
            if v <= 0:
                return out | {
                    "title": f"An interview cannot take {show(v)} minutes",
                    "say": "The clock was wrong, or the time was typed wrongly.",
                    "form": self.form(pos, [col]),
                }
            bars = [
                {"label": "This one", "value": v, "text": f"{show(v)} minutes", "hot": True},
                {"label": "Typical", "value": usual, "text": f"{show(round(usual, 1))} minutes"},
            ]
            short = v < usual
            return out | {
                "title": f"This interview took {'only ' if short else ''}{show(v)} minutes",
                "say": "There was hardly time to ask the questions."
                if short
                else "The form was probably left open.",
                "charts": [{"title": "", "bars": bars}],
            }

        kinds = (
            [p for p in rows if 0 < took.iloc[p] < usual],
            [p for p in rows if took.iloc[p] <= 0],
            [p for p in rows if took.iloc[p] >= usual],
        )
        kinds[0].sort(key=lambda p: took.iloc[p])
        firsts = [k[0] for k in kinds if k]
        return [
            Mistake(
                "rushed",
                "interview_duration",
                "Rushed interviews",
                "Some interviews were far too short for every question to have been asked.",
                "Listen to a recording, or phone the family and ask two or three questions again.",
                r.status,
                rows={
                    p: f"Took {show(took.iloc[p])} minutes; a typical one takes {usual:.0f}"
                    for p in rows
                },
                make=make,
                order=firsts + [p for k in kinds for p in k[1:]],
            )
        ]

    def missing(self) -> list[Mistake]:
        r = self.result("missingness")
        if not r:
            return []
        df, out = self.df, []
        where: dict[int, str] = {}
        averages: dict[str, tuple[float, float]] = {}
        if r.metrics.get("hidden_numeric_codes"):
            for c in df.columns:
                values = pd.to_numeric(df[c], errors="coerce")
                hit = (sentinel_mask(df[c], self.cfg.sentinels) & values.notna()).to_numpy()
                if c == self.cfg.id_col or not hit.any():
                    continue
                averages[c] = (float(values[~hit].mean()), float(values.mean()))
                for p in np.flatnonzero(hit):
                    where.setdefault(int(p), str(c))
        if where:

            def make(pos: int) -> dict[str, Any]:
                c = where[pos]
                true, wrong = averages[c]
                v = show(self.cell(pos, c))
                return {
                    "title": f"{v} was typed instead of an answer",
                    "say": f"It means “no answer”, but a computer counts it as a real number. "
                    f"It moves the average from {show(round(true))} to {show(round(wrong))}.",
                    "form": self.form(pos, [c]),
                    "where": self.where(pos),
                    "rows": [pos],
                }

            out.append(
                Mistake(
                    "codes",
                    "missingness",
                    "Codes typed as numbers",
                    "A code such as -99 stands for “no answer”, but it is counted as a number.",
                    "Replace these codes with empty cells before working out any average.",
                    r.status,
                    rows={
                        p: f"{show(self.cell(p, c))} typed in “{c}”"
                        for p, c in sorted(where.items())
                    },
                    make=make,
                )
            )
        gaps = [
            self._who_skipped(str(q["column"]), str(q["top_predictors"]).split(", ")[0])
            for q in r.tables.get("mar_predictability", [])
            if q["evidence_against_mcar"] and q["column"] in df.columns
        ]
        gaps = [g for g in gaps if g]
        if gaps:
            blank = np.zeros(len(df), dtype=bool)
            for _, mask in gaps:
                blank |= mask
            out.append(
                Mistake(
                    "skipped",
                    "missingness",
                    "Who skipped a question",
                    "One kind of person skipped a question more than others, so the average of "
                    "the answers that are left is not fair to everyone.",
                    "Say so when you report the average, or compare groups one at a time.",
                    r.status,
                    area=np.flatnonzero(blank),
                    overall=[g for g, _ in gaps],
                )
            )
        most = sorted(r.tables.get("missing_by_column", []), key=lambda q: -q["missing_pct"])
        most = [q for q in most if q["missing_pct"] >= 5][:5]
        if most and not gaps:
            top = most[0]
            empty = top["missing_pct"] >= 99.95
            out.append(
                Mistake(
                    "skipped",
                    "missingness",
                    "Missing answers",
                    "Some questions have many empty cells.",
                    "Check whether the question was meant for everyone. If it was, find out why "
                    "it was skipped before using it.",
                    r.status,
                    overall=[
                        {
                            "title": f"“{top['column']}” is completely empty"
                            if empty
                            else f"Many people have no answer for “{top['column']}”",
                            "say": "Nobody has an answer in this column."
                            if empty
                            else f"{top['missing_pct']:.0f} of every 100 cells are empty.",
                            "charts": [
                                {
                                    "title": "Empty cells, out of every 100",
                                    "bars": [
                                        {
                                            "label": str(q["column"]),
                                            "value": q["missing_pct"],
                                            "text": f"{q['missing_pct']:.0f}",
                                            "hot": i == 0,
                                        }
                                        for i, q in enumerate(most)
                                    ],
                                }
                            ],
                            "where": [["Where", f"The column “{top['column']}”"]],
                            "rows": [],
                        }
                    ],
                )
            )
        return out

    def _who_skipped(self, col: str, by: str) -> tuple[dict[str, Any], np.ndarray] | None:
        """Describe the group that skipped `col` most, split on its best predictor."""
        df = self.df
        blank = (df[col].isna() | sentinel_mask(df[col], self.cfg.sentinels)).to_numpy()
        if by not in df.columns:
            return None
        values = pd.to_numeric(df[by], errors="coerce")
        best: tuple[float, str, str, np.ndarray] | None = None
        if values.notna().mean() > 0.9 and values.nunique() > 8:
            for cut in sorted({round(float(values.quantile(q / 10))) for q in range(2, 9)}):
                high = (values >= cut).to_numpy()
                n1, n0 = high.sum(), (~high).sum()
                if min(n1, n0) < 20:
                    continue
                gap = blank[high].mean() - blank[~high].mean()
                score = abs(gap) * np.sqrt(n1 * n0)
                if best is None or score > best[0]:
                    names = (f"{by} {show(cut)} or more", f"{by} under {show(cut)}")
                    best = (score, *names, high) if gap > 0 else (score, names[1], names[0], ~high)
        else:
            for v, n in df[by].astype(str).value_counts().items():
                hit = (df[by].astype(str) == v).to_numpy()
                if n < 20 or n > len(df) - 20:
                    continue
                gap = blank[hit].mean() - blank[~hit].mean()
                if best is None or gap * np.sqrt(n) > best[0]:
                    best = (gap * np.sqrt(n), f"{by}: {show(v)}", "Everyone else", hit)
        if best is None:
            return None
        _, label, rest, group = best
        a, b = 100 * blank[group].mean(), 100 * blank[~group].mean()
        return (
            {
                "title": f"Some people skipped “{col}” more than others",
                "say": f"{label[:1].upper()}{label[1:]}: {a:.0f} of every 100 gave no answer. "
                f"{rest[:1].upper()}{rest[1:]}: {b:.0f}. "
                "The average now mostly describes the second group.",
                "charts": [
                    {
                        "title": "No answer, out of every 100 people",
                        "bars": [
                            {"label": label, "value": a, "text": f"{a:.0f}", "hot": True},
                            {"label": rest, "value": b, "text": f"{b:.0f}"},
                        ],
                    }
                ],
                "where": [["Where", f"{int(blank.sum()):,} empty cells in “{col}”"]],
                "rows": [],
            },
            blank,
        )

    def rounding(self) -> list[Mistake]:
        r, col = self.result("age_heaping"), self.cfg.age_col
        index = r.metrics.get("whipple_index") if r else None
        table = r.tables.get("age_counts") if r else None
        if not index or index < 105 or not table or not col:
            return []
        count = {int(q["age"]): int(q["count"]) for q in table}
        peak = max(range(25, 61, 5), key=lambda a: count.get(a, 0) - count.get(a + 1, 0))
        rounded = 100 * max(0.0, index / 500 - 0.2) / 0.8
        ages = pd.to_numeric(self.df[col], errors="coerce")
        area = np.flatnonzero((ages.between(23, 62) & (ages % 5 == 0)).to_numpy())
        return [
            Mistake(
                "rounding",
                "age_heaping",
                "Rounded ages",
                "Many people gave a round age such as 30 or 40, not their real one.",
                "Next time, ask for the date of birth or look at an ID card. For now, use age "
                "groups such as 23–27 and 28–32, not single ages.",
                r.status,
                area=area,
                overall=[
                    {
                        "title": f"Too many people say they are {peak}",
                        "say": f"{count.get(peak, 0):,} people say they are {peak}, but only "
                        f"{count.get(peak + 1, 0):,} say {peak + 1}. In real life these would be "
                        f"about the same. Roughly {rounded:.0f} in every 100 people rounded.",
                        "ages": [
                            {"age": a, "count": count.get(a, 0)}
                            for a in range(max(0, peak - 12), peak + 13)
                        ],
                        "where": [
                            [
                                "Where",
                                f"The column “{col}”. Red ages end in 0 or 5. The data shows "
                                "that people rounded, but not which ones.",
                            ]
                        ],
                        "rows": [],
                    }
                ],
            )
        ]  # fmt: skip

    def weights(self) -> list[Mistake]:
        r, col = self.result("survey_weights"), self.cfg.weight_col
        if not r or not col:
            return []
        w = pd.to_numeric(self.df[col], errors="coerce")
        usual = float(w[w > 0].median())
        heavy = [int(p) for p in np.flatnonzero((w > 10 * usual).to_numpy())]
        heavy.sort(key=lambda p: -w.iloc[p])
        bad = [int(p) for p in self.at(r.flagged_indices) if int(p) not in set(heavy)]
        about = "A weight says how many people one person stands for. Some of these look wrong."
        fix = (
            "Compare these weights with the sampling plan. If one was typed wrongly, correct it. "
            "If they are all right, say in your report that a few people carry much of the result."
        )
        n, worth = int(r.metrics.get("n_valid") or len(self.df)), r.metrics.get("n_eff") or 0
        summary = {
            "title": "The survey is less precise than its size suggests",
            "say": f"It has {n:,} {self.many}. Some count for much more than others, so it is only "
            f"as precise as {worth:,.0f} {self.many} counted equally.",
            "charts": [
                {
                    "title": f"Number of {self.many}",
                    "bars": [
                        {"label": "In the file", "value": n, "text": f"{n:,}"},
                        {"label": "Worth", "value": worth, "text": f"{worth:,.0f}", "hot": True},
                    ],
                }
            ],
            "where": [["Where", f"The column “{col}”"]],
            "rows": [],
        }
        if not heavy and not bad:
            return [
                Mistake(
                    "weights",
                    "survey_weights",
                    "Some people count more",
                    "Some people count for much more than others, on purpose or by mistake.",
                    "Often this is planned, so that small areas are covered. Give the smaller "
                    "number whenever you say how precise the survey is.",
                    r.status,
                    overall=[summary],
                )
            ]
        total = float(w[w > 0].sum())

        def make(pos: int) -> dict[str, Any]:
            v = float(w.iloc[pos]) if pd.notna(w.iloc[pos]) else float("nan")
            out = {"where": self.where(pos), "rows": [pos]}
            if pos not in heavy:
                return out | {
                    "title": "This person counts for nothing or less",
                    "say": f"Their weight is {show(v)}. A weight must be above zero.",
                    "form": self.form(pos, [col]),
                }
            share = 100 * w.iloc[heavy].sum() / total
            return out | {
                "title": f"This person counts as {_times(v / usual)} people",
                "say": f"{len(heavy)} people like this decide {share:.0f}% of the whole result."
                if len(heavy) > 1
                else "One answer can change the whole result.",
                "charts": [
                    {
                        "title": "How much one answer counts",
                        "bars": [
                            {
                                "label": "This person",
                                "value": v / usual,
                                "text": f"{_times(v / usual)} times",
                                "hot": True,
                            },
                            {"label": "Typical", "value": 1, "text": "1 time"},
                        ],
                    }
                ],
            }

        order = heavy[:1] + bad[:1] + heavy[1:] + bad[1:]
        return [
            Mistake(
                "weights",
                "survey_weights",
                "People who count too much",
                about,
                fix,
                r.status,
                rows={
                    p: f"Counts {_times(w.iloc[p] / usual)} times as much as a typical person"
                    if p in set(heavy)
                    else f"Weight is {show(w.iloc[p])}"
                    for p in order
                },
                make=make,
                order=order,
                summary=summary,
            )
        ]

    def same_answer(self) -> list[Mistake]:
        r = self.result("straightlining")
        cols = [c for c in self.cfg.battery_cols if c in self.df.columns]
        if not r or len(cols) < 3:
            return []
        rows = np.flatnonzero(straightlining_mask(self.df, cols).to_numpy())

        def make(pos: int) -> dict[str, Any]:
            return {
                "title": f"The same answer to all {len(cols)} questions",
                "say": "They may really feel this way. Or they stopped listening and kept "
                "saying the same thing.",
                "form": self.form(pos, cols[:5]),
                "where": self.where(pos),
                "rows": [int(pos)],
            }

        return [
            Mistake(
                "same",
                "straightlining",
                "Same answer every time",
                "Some people gave one answer to a whole block of questions.",
                "Keep them unless something else is wrong too, such as a very short interview.",
                r.status,
                rows={int(p): f"Same answer to all {len(cols)} rating questions" for p in rows},
                make=make,
            )
        ]

    def digits(self) -> list[Mistake]:
        r = self.result("benford_digit_test")
        bad = [q for q in r.tables.get("benford_columns", []) if q["status"] in RAISED] if r else []
        out = []
        for q in bad:
            table = r.tables.get(f"benford_{q['column']}", [])
            if not table:
                continue
            worst = max(table, key=lambda d: abs(d["observed_pct"] - d["expected_pct"]))
            out.append(
                {
                    "title": f"The amounts in “{q['column']}” look made up",
                    "say": f"In real amounts, about {worst['expected_pct']:.0f} of every 100 start "
                    f"with a {worst['digit']}. Here {worst['observed_pct']:.0f} do. People who "
                    "invent numbers do not know this rule.",
                    "digits": [
                        {k: d[k] for k in ("digit", "observed_pct", "expected_pct")} for d in table
                    ],
                    "where": [
                        ["Where", f"The whole column “{q['column']}”, not any single row"]
                    ],
                    "rows": [],
                }
            )  # fmt: skip
        if not out:
            return []
        return [
            Mistake(
                "digits",
                "benford_digit_test",
                "Amounts that look made up",
                "The first digits of real amounts follow a known pattern. These do not.",
                "Ask for receipts for a few of them. Fixed prices can also cause this, so ask "
                "before you judge.",
                r.status,
                overall=out,
            )
        ]

    def extremes(self) -> list[Mistake]:
        r = self.result("numeric_outliers")
        cols = [c for c in self.cfg.numeric_audit_cols if c in self.df.columns]
        rows = [int(p) for p in self.at(r.flagged_indices)] if r else []
        if not rows or not cols:
            return []
        nums = self.df[cols].apply(pd.to_numeric, errors="coerce")
        mid = nums.median()
        spread = (nums - mid).abs().median().replace(0, np.nan)
        far = ((nums - mid).abs() / spread).fillna(0)

        def make(pos: int) -> dict[str, Any]:
            c = str(far.iloc[pos].idxmax())
            v = float(nums[c].iloc[pos])
            return {
                "title": f"“{c}” is far from everyone else’s",
                "say": "An extra zero or a missing dot can do this. It can also be real.",
                "charts": [
                    {
                        "title": c,
                        "bars": [
                            {"label": "This one", "value": v, "text": show(v), "hot": True},
                            {"label": "Typical", "value": float(mid[c]), "text": show(mid[c])},
                        ],
                    }
                ],
                "where": self.where(pos),
                "rows": [pos],
            }

        return [
            Mistake(
                "extremes",
                "numeric_outliers",
                "Numbers far from the rest",
                "Some numbers are much bigger or smaller than all the others.",
                "Check for an extra zero. Do not delete a number only because it is large.",
                r.status,
                rows={p: f"“{far.iloc[p].idxmax()}” is far from the rest" for p in rows},
                make=make,
                order=sorted(rows, key=lambda p: -far.iloc[p].max()),
            )
        ]


def explain(report: AuditReport) -> list[Mistake]:
    """List every kind of mistake found, the easiest to grasp first."""
    if report._source_df is None or report._source_df.empty:
        return []
    e = _Explainer(report)
    found = [
        *e.interviewer(), *e.copies(), *e.impossible(), *e.rushed(), *e.missing(),
        *e.rounding(), *e.weights(), *e.same_answer(), *e.digits(), *e.extremes(),
    ]  # fmt: skip
    first = ["interviewer", "copies", "impossible", "rushed", "codes", "rounding", "weights"]
    return sorted(found, key=lambda m: first.index(m.id) if m.id in first else len(first))


def as_dicts(found: list[Mistake], answers: bool, limit: int = 60) -> list[dict[str, Any]]:
    """Make the mistakes ready for JSON."""
    return [
        {
            "id": m.id,
            "check": m.check,
            "title": m.title,
            "about": m.about,
            "fix": m.fix,
            "level": m.level,
            "pattern": m.pattern,
            "count": len(m.positions()),
            "examples": m.examples(answers, limit),
        }
        for m in found
    ]
