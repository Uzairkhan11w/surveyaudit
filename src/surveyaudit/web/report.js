/* Draws an audit report. Used by the web app and inlined into every downloaded report.
   All survey text goes through textContent, so nothing in the data can run as code. */
(function (global) {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const BLUE = "#2f50f5", HOT = "#f04a2a", INK = "#0c1330", LINE = "#dfe4f3", MUTE = "#b9c6e4";

  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    fill(el, attrs, kids);
    return el;
  }
  function s(tag, attrs, ...kids) {
    const el = document.createElementNS(NS, tag);
    fill(el, attrs, kids);
    return el;
  }
  function fill(el, attrs, kids) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
  }
  const num = (v, d) => v == null ? "–" : Number(v).toLocaleString("en-GB", { maximumFractionDigits: d == null ? 1 : d });
  const plural = (n, one, many) => `${num(n, 0)} ${n === 1 ? one : many || one + "s"}`;

  /* ---------- tooltip ---------- */
  let tip;
  function hover(el, title, text) {
    const show = (e) => {
      if (!tip) document.body.append(tip = h("div", { class: "sa-tip", role: "status" }));
      tip.replaceChildren(h("b", null, title), h("br"), text);
      tip.classList.add("sa-on");
      const w = tip.offsetWidth, x = Math.min(e.clientX + 14, innerWidth - w - 8);
      tip.style.left = Math.max(8, x) + "px";
      tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 12) + "px";
    };
    el.addEventListener("pointermove", show);
    el.addEventListener("pointerdown", show);
    el.addEventListener("pointerleave", () => tip && tip.classList.remove("sa-on"));
    return el;
  }

  /* ---------- charts: each is a function of the available width ---------- */
  function responsive(draw, label) {
    const box = h("div");
    let last = 0;
    const paint = () => {
      const w = Math.floor(box.clientWidth);
      if (!w || w === last) return;
      last = w;
      const svg = draw(w);
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", label);
      box.replaceChildren(svg);
    };
    new ResizeObserver(paint).observe(box);
    return box;
  }

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = 10 ** Math.floor(Math.log10(v));
    return [1, 1.2, 1.6, 2, 2.4, 3, 4, 5, 6, 8, 10].find((m) => m * p >= v) * p;
  }

  const roundTop = (x, y, w, ht, r) => {
    r = Math.min(r, w / 2, ht);
    return `M${x},${y + ht}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + ht}Z`;
  };
  const roundRight = (x, y, w, ht, r) => {
    r = Math.min(r, ht / 2, w);
    return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + ht - r}Q${x + w},${y + ht} ${x + w - r},${y + ht}H${x}Z`;
  };

  /* opts: value, hot, tick(label under a column or null), tip -> [title, text], ref {v,label},
     mark(row) -> expected value drawn as a short line, unit */
  function columns(rows, opts) {
    return responsive((W) => {
      const H = opts.height || 220, L = 44, B = 24, T = opts.callouts ? 22 : 14, iw = W - L, ih = H - B - T;
      const top = niceMax(Math.max(...rows.map((r) => Math.max(opts.value(r), opts.mark ? opts.mark(r) : 0)), opts.ref ? opts.ref.v : 0));
      const y = (v) => T + ih * (1 - v / top);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H });
      for (const g of [0, 0.5, 1]) {
        svg.append(s("line", { x1: L, x2: W, y1: y(top * g), y2: y(top * g), stroke: LINE }),
          s("text", { x: L - 8, y: y(top * g) + 4, "text-anchor": "end" }, num(top * g) + (opts.unit || "")));
      }
      const slot = iw / rows.length, bw = Math.min(opts.maxBar || 24, Math.max(1, slot - Math.min(2, slot * 0.25)));
      const every = opts.tickEvery ? Math.max(1, Math.ceil((opts.tickMin || 26) / (slot * opts.tickEvery))) : 1;
      rows.forEach((r, i) => {
        const x = L + slot * i + (slot - bw) / 2, v = opts.value(r), ht = Math.max(v > 0 ? 1.5 : 0, ih * v / top);
        const hit = s("rect", { class: "sa-hit", x: L + slot * i, y: T, width: slot, height: ih });
        const bar = s("path", { class: "sa-bar", d: roundTop(x, y(0) - ht, bw, ht, 4), fill: opts.hot(r) ? HOT : (opts.base || BLUE) });
        const [a, b] = opts.tip(r);
        svg.append(hover(hit, a, b), hover(bar, a, b));
        if (opts.mark) svg.append(s("line", { x1: x - 5, x2: x + bw + 5, y1: y(opts.mark(r)), y2: y(opts.mark(r)), stroke: INK, "stroke-width": 2.5 }));
        const t = opts.tick(r, i);
        if (t != null && (!opts.tickEvery || (i / opts.tickEvery) % every === 0)) svg.append(s("text", { x: x + bw / 2, y: H - 6, "text-anchor": "middle" }, t));
      });
      for (const [i, text] of opts.callouts ? opts.callouts(W) : []) {
        const v = opts.value(rows[i]);
        svg.append(s("text", { class: "sa-strong", x: L + slot * (i + 0.5), y: y(v) - 7, "text-anchor": "middle" }, text));
      }
      if (opts.ref) svg.append(
        s("line", { x1: L, x2: W, y1: y(opts.ref.v), y2: y(opts.ref.v), stroke: "#55617e", "stroke-width": 1.5, "stroke-dasharray": "6 4" }),
        s("text", { class: "sa-strong", x: W, y: y(opts.ref.v) - 6, "text-anchor": "end" }, opts.ref.label));
      return svg;
    }, opts.label);
  }

  function bars(rows, opts) {
    return responsive((W) => {
      const rh = 30, L = Math.min(W * 0.36, opts.labelWidth || 150), R = 64, T = opts.ref ? 20 : 4;
      const H = T + rows.length * rh + 4, iw = W - L - R;
      const top = Math.max(...rows.map(opts.value), opts.ref ? opts.ref.v * 1.05 : 0) || 1;
      const x = (v) => L + iw * v / top;
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H });
      rows.forEach((r, i) => {
        const y = T + i * rh, v = opts.value(r), [a, b] = opts.tip(r);
        const name = String(opts.name(r)), fit = Math.floor(L / 7.2);
        svg.append(
          s("text", { class: opts.hot(r) ? "sa-strong" : null, x: L - 12, y: y + 19, "text-anchor": "end" }, name.length > fit ? name.slice(0, fit - 1) + "…" : name),
          hover(s("rect", { class: "sa-hit", x: 0, y, width: W, height: rh }), a, b),
          hover(s("path", { class: "sa-bar", d: roundRight(L, y + 6, Math.max(2, x(v) - L), rh - 12, 4), fill: opts.hot(r) ? HOT : (opts.base || BLUE) }), a, b),
          s("text", { class: "sa-strong", x: x(v) + 8, y: y + 19 }, opts.show(r)));
      });
      if (opts.ref) svg.append(
        s("line", { x1: x(opts.ref.v), x2: x(opts.ref.v), y1: T, y2: H, stroke: "#55617e", "stroke-width": 1.5, "stroke-dasharray": "6 4" }),
        s("text", { class: "sa-strong", x: x(opts.ref.v), y: 12, "text-anchor": x(opts.ref.v) > W * 0.7 ? "end" : "middle" }, opts.ref.label));
      return svg;
    }, opts.label);
  }

  function chart(title, text, ...body) {
    return h("div", { class: "sa-chart" }, h("h4", null, title), text && h("p", null, text), body);
  }
  function legend(...items) {
    return h("div", { class: "sa-legend" }, items.map(([color, text, tick]) =>
      h("span", null, h("i", { style: `background:${color}`, class: tick ? "sa-tick" : null }), text)));
  }
  function table(rows, cols) {
    cols = cols || Object.keys(rows[0]).map((k) => ({ key: k }));
    const isNum = (c) => rows.every((r) => r[c.key] == null || typeof r[c.key] === "number");
    return h("div", { class: "sa-scroll" }, h("table", null,
      h("thead", null, h("tr", null, cols.map((c) => h("th", { class: isNum(c) ? "sa-num" : null }, c.title || c.key.replace(/_/g, " "))))),
      h("tbody", null, rows.map((r) => h("tr", null, cols.map((c) => {
        const v = r[c.key];
        const cls = [isNum(c) && "sa-num", c.flag && c.flag(r) && "sa-flag"].filter(Boolean).join(" ");
        return h("td", { class: cls || null }, v == null ? "–" : typeof v === "number" ? num(v, 3) : typeof v === "boolean" ? (v ? "yes" : "no") : String(v));
      }))))));
  }
  const numbers = (rows, cols) => h("details", { class: "sa-more" }, h("summary", null, "Show the numbers"), table(rows, cols));

  function ageChart(rows, height, callouts) {
    const upto = rows.slice(0, 1 + Math.max(10, ...rows.filter((r) => r.count).map((r) => r.age)));
    return columns(upto, {
      height: height || 240, callouts, value: (r) => r.count, hot: (r) => r.age % 5 === 0, tick: (r) => r.age % 10 === 0 ? r.age : null, tickEvery: 10,
      tip: (r) => [`Age ${r.age}`, plural(r.count, "person", "people")],
      label: "Number of people reporting each age. Ages ending in 0 or 5 are highlighted.",
    });
  }

  /* ---------- what each check means, in plain words ---------- */
  const METRIC = { dk_refusal_rate: "“don’t know” and refusals", duplicate_fp_rate: "copied interviews", straightline_rate: "same answer throughout", duration: "interview length", outcome: "main answer" };

  const CHECKS = {
    age_heaping: {
      title: "Rounded ages", ask: "Do people give their real age?",
      figure: (m) => m.whipple_index == null ? ["–", ""] : [num(Math.max(0, m.whipple_index - 100), 0) + "%", "too many ages ending in 0 or 5"],
      next: "Ask for a date of birth or check an ID card. Do not publish single-year ages from this file; group them into bands that start at 3 or 8, such as 23–27, so each band contains one rounded age.",
      draw(c) {
        const out = [], t = c.tables;
        if (t.age_counts && t.age_counts.some((r) => r.count)) out.push(chart("Ages as reported", "In a real population neighbouring ages are about equally common. Spikes at 0 and 5 mean people are rounding.",
          legend([HOT, "Age ends in 0 or 5"], [BLUE, "Any other age"]), ageChart(t.age_counts)));
        if (t.myers_digit_profile) out.push(chart("Last digit of the age", "After allowing for a population that thins with age, every digit should hold 10%.",
          columns(t.myers_digit_profile, { height: 190, unit: "%", value: (r) => r.percent, hot: (r) => r.digit % 5 === 0, tick: (r) => r.digit, ref: { v: 10, label: "Expected 10%" }, tip: (r) => [`Ends in ${r.digit}`, `${num(r.percent)}% of people`], label: "Share of ages ending in each digit" }),
          numbers(t.myers_digit_profile)));
        return out;
      },
    },
    duplicates: {
      title: "Copied interviews", ask: "Was any interview entered twice or cloned?",
      figure: (m, c) => [num(c.n_flagged, 0), c.n_flagged === 1 ? "row involved" : "rows involved"],
      next: "Pull the original forms or audio for each pair. A repeated ID is often a sync error; two different IDs with the same answers needs a call-back.",
      draw: (c) => c.tables.near_copy_pairs ? [chart("Near-copies", "These pairs agree on almost everything, including answers that few other people gave.",
        table(c.tables.near_copy_pairs.slice(0, 25), [{ key: "row_a", title: "row" }, { key: "row_b", title: "matches row" }, { key: "match_pct", title: "% the same" }, { key: "differs_on", title: "differs only on" }]))] : [],
    },
    enumerator_anomalies: {
      title: "Unusual interviewer", ask: "Does one interviewer’s work stand out?",
      figure: (m) => m.n_flagged_enumerators == null ? ["–", ""] : [num(m.n_flagged_enumerators, 0), `of ${m.n_enumerators_eligible} interviewers`],
      next: "Re-visit a random handful of the flagged interviewer’s households before saying anything. Being different is not the same as being dishonest.",
      draw(c) {
        const rows = c.tables.enumerator_summary || [], flags = c.tables.enumerator_flags || [], bad = new Set(flags.map((f) => f.enumerator)), out = [];
        const timed = rows.filter((r) => r.median_duration != null).slice(0, 30);
        if (timed.length) out.push(chart("Typical interview length", "Median minutes per interview. Flags compare each interviewer with colleagues in the same places.",
          bad.size ? legend([HOT, "Flagged"], [BLUE, "Not flagged"]) : null,
          bars(timed, { value: (r) => r.median_duration, hot: (r) => bad.has(r.enumerator), name: (r) => r.enumerator, show: (r) => num(r.median_duration), tip: (r) => [r.enumerator, `${num(r.median_duration)} minutes over ${plural(r.n_interviews, "interview")}`], label: "Median interview length by interviewer" })));
        if (flags.length) out.push(chart("What was flagged", null, table(flags.map((f) => ({ who: f.enumerator, what: METRIC[f.metric] || f.metric, theirs: f.enum_value, others: f.peer_value, compared: f.matched_on, q: f.q_value < 0.001 ? "under 0.001" : num(f.q_value, 3) })),
          [{ key: "who", title: "interviewer" }, { key: "what", title: "on" }, { key: "theirs", title: "theirs" }, { key: "others", title: "colleagues" }, { key: "compared", title: "compared within" }, { key: "q", title: "adjusted p" }])));
        if (rows.length) out.push(numbers(rows));
        return out;
      },
    },
    interview_duration: {
      title: "Rushed interviews", ask: "Were interviews rushed?",
      figure: (m) => m.n_speeders == null ? ["–", ""] : [num(m.n_speeders, 0), "rushed"],
      next: "Listen to a few recordings of the shortest interviews. Set a minimum time in the data-collection app.", draw: () => [],
    },
    missingness: {
      title: "Missing answers", ask: "What is missing, and is it random?",
      figure: (m) => [num(m.overall_missing_pct) + "%", "of cells empty"],
      next: "Replace codes such as -99 with blanks before computing any average. If who refuses is predictable, averages of the remaining answers are biased: model it or report bounds.",
      draw(c) {
        const out = [], rows = (c.tables.missing_by_column || []).filter((r) => r.total_missing > 0).slice(0, 12), mar = c.tables.mar_predictability;
        if (rows.length) out.push(chart("Most-skipped questions", null, bars(rows, { labelWidth: 190, base: MUTE, value: (r) => r.missing_pct, hot: () => false, name: (r) => r.column, show: (r) => num(r.missing_pct) + "%", tip: (r) => [r.column, `${plural(r.nan_count, "blank")}, ${plural(r.sentinel_count, "missing-value code")}`], label: "Share missing by question" })));
        if (mar) out.push(chart("Can we predict who skipped?", "0.5 is a coin toss. 0.65 or more means skipping follows a pattern.", table(mar, [{ key: "column", title: "question" }, { key: "missing_pct", title: "% missing" }, { key: "cv_auc", title: "predictability (AUC)", flag: (r) => r.evidence_against_mcar }, { key: "top_predictors", title: "best predictors" }])));
        return out;
      },
    },
    survey_weights: {
      title: "People who count too much", ask: "Do a few people count for too much?",
      figure: (m) => m.n_eff == null ? ["–", ""] : [num(m.n_eff, 0), `is what ${num(m.n_valid, 0)} are worth`],
      next: "Check the largest weights against the sampling plan. If they are right, report the effective sample size; if not, trim them and say so.",
      draw(c) {
        const rows = c.tables.stratum_weights || [], m = c.metrics;
        const out = [];
        if (rows.length > 1) out.push(chart("Loss of precision by area", "Design effect from unequal weights. 1 means no loss; 3 means each area needs three times the interviews for the same precision.",
          bars(rows.slice(0, 40), { value: (r) => r.deff_w, hot: (r) => r.deff_w >= 3.5, name: (r) => r.stratum, show: (r) => num(r.deff_w, 2), tip: (r) => [r.stratum, `${num(r.n, 0)} interviews carry the information of ${num(r.n_eff, 0)}`], label: "Design effect by stratum" }), numbers(rows)));
        if (m.cluster_icc != null) out.push(h("p", { class: "sa-say" }, `People in the same cluster resemble each other: intraclass correlation ${num(m.cluster_icc, 3)}, which multiplies variance by about ${num(m.deff_cluster_approx, 1)}.`));
        return out;
      },
    },
    logic_rules: {
      title: "Impossible answers", ask: "Do answers contradict each other?",
      figure: (m) => m.total_violations == null ? ["–", ""] : [num(m.total_violations, 0), m.total_violations === 1 ? "contradiction" : "contradictions"],
      next: "Correct from the original form where you can. Add the same rule to the data-collection app so it is caught at the doorstep.",
      draw: (c) => c.tables.logic_rule_summary ? [table(c.tables.logic_rule_summary, [{ key: "description", title: "rule" }, { key: "checked", title: "rows checked" }, { key: "violations", title: "broken", flag: (r) => r.violations > 0 }])] : [],
    },
    straightlining: {
      title: "Same answer every time", ask: "Did people stop reading the questions?",
      figure: (m) => m.straightline_rate_pct == null ? ["–", ""] : [num(m.straightline_rate_pct) + "%", "of interviews"],
      next: "Some people truly feel the same about everything. Look at these rows alongside interview length before excluding any.", draw: () => [],
    },
    benford_digit_test: {
      title: "Amounts that look made up", ask: "Do money amounts look invented?",
      figure: (m) => m.n_tested ? [num(m.n_nonconforming, 0), `of ${plural(m.n_tested, "column")} tested`] : ["–", ""],
      next: "A mismatch has honest explanations, such as price points and fixed payments. Treat it as a question to ask, never as evidence by itself.",
      draw(c) {
        const cols = c.tables.benford_columns || [];
        const out = cols.filter((k) => c.tables["benford_" + k.column]).map((k) => chart(k.column,
          `Average gap from Benford’s Law: ${num(k.mad * 100, 2)} points. Chance alone gives about ${num(k.mad_expected_by_chance * 100, 2)} with ${num(k.n_positive, 0)} amounts.`,
          legend([k.status === "PASS" ? BLUE : HOT, "This survey"], [INK, "Benford’s Law", true]),
          columns(c.tables["benford_" + k.column], { height: 190, unit: "%", value: (r) => r.observed_pct, hot: () => k.status !== "PASS", mark: (r) => r.expected_pct, tick: (r) => r.digit, tip: (r) => [`Starts with ${r.digit}`, `${num(r.observed_pct)}% here, ${num(r.expected_pct)}% expected`], label: "First digits of " + k.column })));
        const skipped = cols.filter((k) => k.status.startsWith("SKIPPED"));
        if (skipped.length) out.push(chart("Left out on purpose", "Benford’s Law does not apply to these columns, so they were not tested.", table(skipped, [{ key: "column" }, { key: "detail", title: "why" }])));
        return out;
      },
    },
    numeric_outliers: {
      title: "Numbers far from the rest", ask: "Are any numbers far outside the rest?",
      figure: (m) => m.n_flagged_rows == null ? ["–", ""] : [num(m.n_flagged_rows, 0), m.n_flagged_rows === 1 ? "row to look at" : "rows to look at"],
      next: "Look for slipped decimals and extra zeros. Real rich households exist, so do not delete a value just for being large.",
      draw: (c) => c.tables.numeric_outliers ? [numbers(c.tables.numeric_outliers)] : [],
    },
  };

  const WORD = { FAIL: "Problem", WARNING: "Check", PASS: "Fine", SKIPPED: "Not run" };
  const RANK = { FAIL: 0, WARNING: 1, PASS: 2, SKIPPED: 3 };
  const ICON = { FAIL: "M3 3l6 6M9 3l-6 6", WARNING: "M6 2.2v4.4M6 9.4v.2", PASS: "M2.5 6.3l2.4 2.4 4.6-5", SKIPPED: "M3 6h6" };
  const state = (c) => c.status.startsWith("SKIPPED") ? "SKIPPED" : c.status;
  const mark = (st) => h("span", { class: "sa-mark sa-" + st, "aria-hidden": "true" }, s("svg", { viewBox: "0 0 12 12", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round" }, s("path", { d: ICON[st] })));

  function item(c) {
    const st = state(c), info = CHECKS[c.name] || { title: c.name, ask: "", figure: () => ["", ""], draw: () => [] };
    const [big, small] = st === "SKIPPED" ? ["–", "not run"] : info.figure(c.metrics, c);
    const body = h("div", { class: "sa-body" });
    const el = h("details", { class: "sa-item sa-" + st, "data-check": c.name },
      h("summary", null, mark(st),
        h("span", { class: "sa-name" }, info.title, h("small", null, `${WORD[st]}. ${info.ask}`)),
        h("span", { class: "sa-say" }, c.summary),
        h("span", { class: "sa-figure" }, h("b", null, big), h("small", null, small)),
        s("svg", { class: "sa-chevron", viewBox: "0 0 14 14", fill: "none", stroke: "currentColor", "stroke-width": 2, "aria-hidden": "true" }, s("path", { d: "M2.5 5l4.5 4.5L11.5 5" }))),
      body);
    let drawn = false;
    const draw = () => {
      if (drawn) return;
      drawn = true;
      if (st === "FAIL" || st === "WARNING") body.append(h("p", { class: "sa-next" }, h("b", null, "What to do"), info.next));
      if (st !== "SKIPPED") body.append(...info.draw(c));
      if (c.notes.length) body.append(h("details", { class: "sa-more", open: st === "SKIPPED" }, h("summary", null, "Technical notes"), h("ul", { class: "sa-notes" }, c.notes.map((n) => h("li", null, n)))));
      if (!body.children.length) body.append(h("p", { class: "sa-say" }, c.summary));
    };
    el.addEventListener("toggle", () => el.open && draw());
    return el;
  }

  /* ---------- one mistake in plain words: what, where, what to do ---------- */
  function form(f) {
    const two = f.heads.length > 1;
    return h("table", { class: "sa-form" + (two ? " sa-two" : "") },
      h("thead", null, h("tr", null, h("th", null, two ? "Question" : ""), f.heads.map((t) => h("th", null, t)), two ? h("th") : null)),
      h("tbody", null, f.fields.map((q) => h("tr", { class: q.mark === "bad" ? "sa-bad" : null },
        h("th", { scope: "row" }, q.name), q.values.map((v) => h("td", null, h("span", null, v))), two ? h("td", { class: "sa-same" }, q.values[0] === q.values[1] ? "same" : "different") : null))));
  }
  function compare(c) {
    const top = Math.max(...c.bars.map((b) => Math.abs(b.value))) || 1;
    return h("div", { class: "sa-compare" }, c.title ? h("p", null, c.title) : null, c.bars.map((b) => h("div", { class: b.hot ? "sa-hot" : null },
      h("span", null, b.label), h("i", { style: `width:${Math.max(1.5, 100 * Math.abs(b.value) / top)}%` }), h("b", null, b.text))));
  }
  function evidence(e) {
    const out = [];
    if (e.form) out.push(form(e.form));
    for (const c of e.charts || []) out.push(compare(c));
    if (e.ages) {
      const at = e.ages.length - 13; // the age the title names sits 12 from the end
      out.push(h("div", { class: "sa-chart" }, h("p", null, "How many people gave each age"), columns(e.ages, {
        height: 190, value: (r) => r.count, hot: (r) => r.age % 5 === 0, tick: (r) => r.age % 5 === 0 ? r.age : null, tickEvery: null,
        callouts: () => [[at, num(e.ages[at].count, 0)]], tip: (r) => [`Age ${r.age}`, plural(r.count, "person", "people")], label: "How many people gave each age. Ages ending in 0 or 5 stand out." })));
    }
    if (e.digits) out.push(h("div", { class: "sa-chart" }, h("p", null, "First digit of the amount, out of every 100"), legend([HOT, "This survey"], [INK, "Real amounts", true]), columns(e.digits, {
      height: 190, value: (r) => r.observed_pct, hot: () => true, mark: (r) => r.expected_pct, tick: (r) => r.digit, tip: (r) => [`Starts with ${r.digit}`, `${num(r.observed_pct, 0)} here, ${num(r.expected_pct, 0)} in real amounts`], label: "First digits compared with real amounts" })));
    return out;
  }
  const places = (e) => h("dl", { class: "sa-where" }, e.where.map(([k, v]) => h("div", null, h("dt", null, k), h("dd", null, v))));
  function proof(m, e) {
    return h("div", { class: "sa-proof" }, h("h3", null, e ? e.title : m.title), h("p", { class: "sa-say" }, e ? e.say : m.about),
      e ? h("div", { class: "sa-evidence" }, evidence(e)) : null, e ? places(e) : null, h("div", { class: "sa-fix" }, h("b", null, "What to do"), h("p", null, m.fix)));
  }

  function mistakes(data) {
    const rowsOf = (m) => data.flagged_rows.filter((r) => r.reasons.includes(m.title));
    return h("div", { class: "sa-mistakes" }, data.mistakes.map((m) => {
      if (m.examples.length) return h("article", null, m.examples.map((e) => proof(m, e)));
      const rows = rowsOf(m), first = rows.slice(0, 12).map((r) => String(r.row)).join(", ");
      const card = proof(m, null);
      card.children[1].after(h("dl", { class: "sa-where" }, h("div", null, h("dt", null, "How many"), h("dd", null, plural(m.count, "row"))),
        first ? h("div", null, h("dt", null, data.excel_rows ? "Rows in Excel" : "Rows"), h("dd", null, first + (m.count > 12 ? ` and ${num(m.count - 12, 0)} more` : ""))) : null));
      return h("article", null, card);
    }));
  }

  function rowsToReview(data) {
    if (!data.flagged_rows.length) return null;
    const names = data.mistakes.filter((m) => !m.pattern).map((m) => m.title);
    const body = h("tbody"), buttons = [];
    const show = (name) => {
      const rows = data.flagged_rows.filter((r) => !name || r.reasons.includes(name)).slice(0, 200);
      body.replaceChildren(...rows.map((r) => h("tr", null,
        h("td", { class: "sa-num" }, String(r.row)), h("td", null, r.id == null ? "–" : String(r.id)), h("td", null, r.reasons.join(", ")))));
      buttons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.name === (name || ""))));
    };
    for (const n of ["", ...names]) buttons.push(h("button", { type: "button", "data-name": n, onclick: () => show(n) }, n || "All"));
    show("");
    const cut = data.flagged_rows.length < data.n_rows_to_check ? ` The first ${data.flagged_rows.length} are listed here.` : "";
    return h("section", { class: "sa-rows" }, h("h3", null, "Every row to check"),
      h("p", null, `${plural(data.n_rows_to_check, "row")}, those with the most mistakes first.${cut}`),
      h("div", { class: "sa-filter" }, buttons),
      h("div", { class: "sa-table-card", tabindex: "0" }, h("table", null, h("thead", null, h("tr", null, h("th", { class: "sa-num" }, data.excel_rows ? "Row in Excel" : "Row"), h("th", null, "ID"), h("th", null, "What is wrong"))), body)));
  }

  function findings(data) {
    const sorted = [...data.checks].sort((a, b) => RANK[state(a)] - RANK[state(b)]);
    return h("div", { class: "sa-list" }, sorted.map(item));
  }

  function verdict(data) {
    const n = data.mistakes.length;
    return n ? `${plural(n, "kind")} of mistake found` : "No mistakes found";
  }

  /* opts.tool: the page around it already shows the mistakes, so leave them out */
  function mount(el, data, opts) {
    const tool = opts && opts.tool, count = (st) => data.checks.filter((c) => state(c) === st).length;
    el.classList.add("sa");
    el.replaceChildren(...[
      tool ? null : h("header", { class: "sa-head" },
        h("p", null, `${data.dataset_name}, ${num(data.n_rows, 0)} rows and ${data.n_cols} columns`),
        h("h2", null, verdict(data))),
      tool ? null : mistakes(data),
      rowsToReview(data),
      h("details", { class: "sa-all" }, h("summary", null, "All ten checks, with the statistics"),
        h("ul", { class: "sa-tally" }, ["FAIL", "WARNING", "PASS", "SKIPPED"].filter(count).map((st) =>
          h("li", null, mark(st), h("span", null, h("b", null, String(count(st))), " " + { FAIL: count(st) === 1 ? "problem" : "problems", WARNING: "to check", PASS: "fine", SKIPPED: "not run" }[st])))),
        findings(data)),
      h("p", { class: "sa-foot" }, "A mistake here is a reason to look again. It does not prove that anyone cheated. Made with surveyaudit, surveyaudit.pages.dev."),
    ].filter(Boolean));
  }

  global.SurveyReport = { mount, verdict, proof, columns, h, num, plural };
})(typeof window === "undefined" ? globalThis : window);
