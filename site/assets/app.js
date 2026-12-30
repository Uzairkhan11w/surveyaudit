/* The tool: pick a file, confirm the columns, see the rows to check. */
(function () {
  "use strict";
  const R = window.SurveyReport, { h, num, plural } = R;
  const $ = (id) => document.getElementById(id);
  const wide = matchMedia("(min-width: 1180px)");
  const ROLES = [
    ["id_col", "Interview ID", "Finds repeated interviews"],
    ["age_col", "Age", "In years"],
    ["enumerator_col", "Interviewer", "Compares interviewers fairly"],
    ["duration_col", "Length", "Minutes per interview"],
    ["weight_col", "Weight", "Checks who counts for how much"],
    ["strata_col", "Area", "District or region"],
    ["psu_col", "Village", "Or any other sampling cluster"],
    ["outcome_col", "Main number", "Such as income or spending"],
    ["household_col", "Household ID", "Only if each row is a person"],
  ];
  const LISTS = [
    ["battery_cols", "Rating questions that share a scale", () => true],
    ["numeric_audit_cols", "Numbers to check for extreme values", (c) => c.numeric],
    ["benford_cols", "Money amounts to test for invented digits", (c) => c.numeric],
  ];
  const OPS = [["ge", "is at least"], ["le", "is at most"], ["between", "is between"], ["eq", "equals"], ["ne", "is not"], ["lt", "is less than the column"], ["not_null", "is filled in"]];
  let survey = null, fixedRules = [], running = false, sample = "careless", shown = null, field = null, perBlock = 1;

  /* ---- Python starts only when somebody means to use it: it is a large download ---- */
  let worker = null, engineReady = false, engineFailed = null, nextId = 0;
  const waiting = new Map();
  const engine = (state, text) => { $("engine").hidden = false; $("engine").dataset.state = state; $("engine").lastElementChild.textContent = text; };
  const fail = (text) => {
    engineFailed = `Python could not start: ${text} Check your connection and reload the page.`;
    engine("error", "Python did not start");
    for (const w of waiting.values()) w.reject(new Error(engineFailed));
    waiting.clear();
  };
  function start() {
    if (worker) return;
    engine("busy", "Starting Python");
    worker = new Worker("/assets/worker.js", { type: "module" });
    worker.onmessage = ({ data }) => {
      if (data.progress) return engine("busy", data.progress);
      if (data.ready) { engineReady = true; return engine("ready", "Python is ready"); }
      if (data.failed) return fail(data.failed);
      const w = waiting.get(data.id);
      waiting.delete(data.id);
      if (w) data.error ? w.reject(new Error(data.error)) : w.resolve(data.result);
    };
    worker.onerror = () => fail("a file did not load.");
  }
  function python(call, ...args) {
    start();
    if (engineFailed) return Promise.reject(new Error(engineFailed));
    return new Promise((resolve, reject) => {
      const id = ++nextId;
      waiting.set(id, { resolve, reject });
      worker.postMessage({ id, call, args });
    });
  }
  const complain = (text) => { $("problem").hidden = !text; $("problem").textContent = text || ""; if (text) $("problem").scrollIntoView({ block: "nearest" }); };

  /* ---- the panel shows one step at a time ---- */
  function step(name) {
    for (const s of ["start", "setup", "result"]) $("step-" + s).hidden = s !== name;
    $("panel").dataset.step = name;
    $("kinds").hidden = name === "setup";
    $("after").hidden = name !== "result";
    $("try-sample").hidden = name !== "start";
    $("panel").scrollTop = 0;
    complain(null);
    layout();
  }
  function layout() {
    if (!field) return;
    const stage = $("stage").getBoundingClientRect(), panel = $("panel").getBoundingClientRect();
    const card = $("card").hidden ? stage.right : $("card").getBoundingClientRect().left;
    if (wide.matches) field.inset({ left: panel.right - stage.left + 18, right: stage.right - card + 18, top: $("caption").getBoundingClientRect().bottom - stage.top + 14, bottom: 96 });
    else field.inset({ left: 12, right: 12, top: 30, bottom: 22 });
  }

  /* ---- the 3D view and what is written over it ---- */
  const unit = () => shown && shown.live !== "file" ? "interview" : "row";
  function caption(name, main, text) { $("cap-name").textContent = name; $("cap-main").textContent = main; $("cap-text").textContent = text; }
  const kinds = () => shown.data.mistakes;
  function describe() {
    const d = shown.data, m = kinds()[shown.kind], block = perBlock === 1 ? `Each block is one ${unit()}.` : `Each block is ${perBlock} ${unit()}s.`;
    if ($("stage").classList.contains("flat")) return caption(d.dataset_name, m ? m.title : R.verdict(d), "The 3D view could not load here. Everything else works.");
    if (!m) return caption(d.dataset_name, "No mistakes found", `${block} None of them stands out.`);
    const one = m.pattern ? (m.count ? "Any of the red ones may be affected." : "This is about the whole survey, so no block is marked.") : perBlock === 1 ? `The ${num(m.count, 0)} red ones have this mistake.` : `Red ones contain this mistake, in ${plural(m.count, "row")} altogether.`;
    caption(d.dataset_name, m.title, `${block} ${one}`);
  }

  /* ---- one mistake at a time: what, where, what to do ---- */
  const nameOf = (row) => { const f = shown.ids.get(row + 2); return f == null ? `Row ${row + 2}` : String(f); };
  function openKind(i, at) {
    shown.kind = i; shown.example = at || 0; shown.clicked = null;
    if (field) field.lens(kinds()[i].id);
    for (const box of [$("kinds"), $("dock")]) [...box.querySelectorAll("button")].forEach((b, q) => b.setAttribute("aria-pressed", String(q === i)));
    const chip = $("dock").children[i];
    if (chip && !wide.matches) $("dock").scrollTo({ left: chip.offsetLeft - 16, behavior: "smooth" });
    describe();
    card();
  }
  function card() {
    const m = kinds()[shown.kind], list = shown.clicked || m.examples, e = list[shown.example];
    $("card").hidden = false;
    $("card-of").textContent = shown.clicked ? "The block you clicked" : `Mistake ${shown.kind + 1} of ${kinds().length}`;
    $("card-body").replaceChildren(R.proof(e.fix ? { fix: e.fix } : m, e));
    $("turn-example").hidden = list.length < 2;
    $("turn-text").textContent = `${shown.example + 1} of ${list.length}`;
    $("next-kind").textContent = shown.clicked ? "Back to the list" : shown.kind + 1 < kinds().length ? "Next mistake" : "Back to the first";
    $("next-kind").hidden = kinds().length < 2 && !shown.clicked;
    $("card").scrollTop = 0;
    const heads = e.form && e.form.heads.length === e.rows.length ? e.form.heads : e.rows.map(nameOf);
    if (field) field.point(e.rows.map((row, i) => ({ row, name: heads[i] })));
    layout();
  }
  function turn(by) { const n = (shown.clicked || kinds()[shown.kind].examples).length; shown.example = (shown.example + by + n) % n; card(); }
  $("prev").addEventListener("click", () => turn(-1));
  $("next").addEventListener("click", () => turn(1));
  $("next-kind").addEventListener("click", () => openKind(shown.clicked ? shown.kind : (shown.kind + 1) % kinds().length));
  /* A block can hold several rows. Explain every row in it that has a mistake, the kind on screen first. */
  async function pick(block) {
    if (!shown) return;
    const now = shown, f = now.data.field, all = kinds(), found = [];
    const has = (row, i) => f.flags[row] >> i & 1, wrong = (row) => all.some((m, i) => !m.pattern && has(row, i));
    const rows = block.rows.filter(wrong).sort((a, b) => has(b, now.kind) - has(a, now.kind)).slice(0, 25);
    for (const row of rows) {
      const before = found.length;
      all.forEach((m, i) => {
        if (m.pattern || !has(row, i)) return;
        const e = m.examples.find((x) => x.rows.includes(row)) || m.examples.find((x) => x.group && x.group === block.group);
        if (e) found.push({ ...e, fix: m.fix, first: i === now.kind, rows: e.group ? [row] : e.rows });
      });
      if (found.length === before && worker && now.live !== "saved") {
        const more = JSON.parse(await python("explain_row", row));
        if (shown !== now) return;
        found.push(...more.map((e) => ({ ...e, fix: "Look at the original form for this row." })));
      }
    }
    found.sort((a, b) => (b.first || 0) - (a.first || 0));
    if (!found.length) {
      const row = block.rows[0], part = all.filter((m, i) => m.pattern && block.rows.some((r) => has(r, i))).map((m) => `“${m.title}”`);
      found.push({ title: "No mistake found here", say: part.length ? `Nothing on this ${unit()} is clearly wrong. It may be part of ${part.join(" and ")}.` : "Every check on this block was fine.",
        fix: "Nothing.", where: [["Row in Excel", String(row + 2)], ...(block.group ? [["Group", block.group]] : [])], rows: [row] });
    }
    now.clicked = found; now.example = 0;
    card();
    if (!wide.matches) $("card").scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
  function list(data) {
    const entry = (m, i) => h("button", { type: "button", "aria-pressed": "false", onclick: () => openKind(i) }, h("span", null, m.title), m.count && !m.pattern ? h("b", null, num(m.count, 0)) : null);
    $("kinds").replaceChildren(...data.mistakes.map((m, i) => h("li", null, entry(m, i))));
    $("dock").replaceChildren(...data.mistakes.map(entry));
  }
  function grouping(groups) {
    const box = $("group");
    box.replaceChildren(...groups.map((g, i) => h("option", { value: i }, g.title)), h("option", { value: "" }, "File order"));
    box.value = groups.length ? 0 : "";
    $("group-box").hidden = !groups.length;
    return groups.length ? 0 : null;
  }
  $("group").addEventListener("change", (e) => field && field.group(e.target.value === "" ? null : Number(e.target.value)));
  document.querySelector(".zoom").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && field) field.zoom(Number(b.dataset.zoom)); });

  let tip = null;
  function hover(block, e) {
    if (!tip) document.body.append(tip = h("div", { class: "sa-tip" }));
    if (!block) return tip.classList.remove("sa-on");
    const rows = block.rows, f = shown && shown.data.field;
    const wrong = f ? kinds().filter((m, i) => !m.pattern && rows.some((r) => f.flags[r] >> i & 1)).map((m) => m.title) : [];
    const lines = [h("b", null, rows.length === 1 ? (shown ? nameOf(rows[0]) : `Row ${rows[0] + 2}`) : `${num(rows.length, 0)} rows, from row ${rows[0] + 2}`)];
    lines.push(!f ? "Not checked yet" : wrong.length ? `${wrong.join(", ")}. Click to see.` : "No mistake found");
    tip.replaceChildren(...lines.flatMap((l, i) => i ? [h("br"), l] : [l]));
    tip.classList.add("sa-on");
    tip.style.left = Math.max(8, Math.min(e.clientX + 16, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 14) + "px";
  }

  function draw(data, busy, focus) {
    const by = grouping(data.groups);
    if (field) perBlock = field.show(data, { group: by, busy, focus });
  }

  function showResult(data, live) {
    shown = { data, live, kind: 0, example: 0, clicked: null, ids: new Map(data.flagged_rows.map((r) => [r.row, r.id])) };
    const first = data.mistakes[0];
    list(data);
    $("card").hidden = !first;
    describe();
    layout();
    draw({ n: data.n_rows, ...data.field }, false, first ? first.id : null);
    if (first) openKind(0); else describe();
    R.mount($("result"), data, { tool: true });
    $("report").hidden = false;
  }

  /* ---- samples were checked in advance by the same code ---- */
  async function openSample(kind) {
    sample = kind;
    for (const b of document.querySelectorAll("[data-sample]")) b.setAttribute("aria-pressed", String(b.dataset.sample === kind));
    try {
      const saved = await fetch(`/data/sample-${kind}.json`).then((r) => { if (!r.ok) throw new Error(); return r.json(); });
      if (sample === kind && $("panel").dataset.step === "start") showResult(saved, "saved");
    } catch { complain("The sample could not be loaded. Check your connection and reload the page."); }
  }
  for (const b of document.querySelectorAll("[data-sample]")) b.addEventListener("click", () => openSample(b.dataset.sample));
  $("try-sample").addEventListener("click", () => open($("cap-name").textContent, null));

  /* ---- step 1: a file ---- */
  const countRows = (bytes) => { let n = 0; for (let i = 0; i < bytes.length; i++) if (bytes[i] === 10) n++; if (bytes.length && bytes.at(-1) !== 10) n++; return Math.max(1, n - 1); };
  async function open(name, bytes) {
    step("start");
    const before = shown;
    $("report").hidden = $("card").hidden = true;
    $("dock").replaceChildren();
    $("kinds").replaceChildren();
    $("panel").classList.add("waiting");
    caption(name, "Reading the file", engineReady ? "" : "The first time takes a little longer, while Python loads into this page.");
    layout();
    draw({ n: bytes ? countRows(bytes) : shown ? shown.data.n_rows : 1000, groups: [] }, true);
    try {
      survey = JSON.parse(await (bytes ? python("load", bytes, name) : python("load_sample", sample)));
      survey.live = bytes ? "file" : "sample";
      shown = null;
      engine("ready", "Python is ready");
      showSetup();
    } catch (e) {
      if (!engineFailed) engine("ready", "Python is ready");
      if (before) showResult(before.data, before.live); else openSample(sample);
      complain(`That file could not be read. ${e.message}`);
    } finally { $("panel").classList.remove("waiting"); }
  }
  async function openFile(file) {
    if (!file) return;
    if (/\.(xlsx?|ods|sav|dta|numbers)$/i.test(file.name)) { step("start"); return complain("This page reads CSV files. Open the file in Excel, SPSS or Stata, save it as CSV, and drop that in."); }
    if (file.size > 200e6) { step("start"); return complain("This file is over 200 MB, more than a browser can handle. Use the Python package for files this large."); }
    scrollTo({ top: 0 });
    open(file.name.replace(/\.\w+$/, ""), new Uint8Array(await file.arrayBuffer()));
  }
  $("file").addEventListener("change", (e) => { openFile(e.target.files[0]); e.target.value = ""; });
  $("drop").addEventListener("pointerenter", start, { once: true });
  $("file").addEventListener("focus", start, { once: true });
  let depth = 0;
  const carries = (e) => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
  addEventListener("dragenter", (e) => { if (carries(e)) { depth++; start(); $("over").hidden = false; } });
  addEventListener("dragleave", (e) => { if (carries(e) && --depth <= 0) { depth = 0; $("over").hidden = true; } });
  addEventListener("dragover", (e) => { if (carries(e)) e.preventDefault(); });
  addEventListener("drop", (e) => { if (!carries(e)) return; e.preventDefault(); depth = 0; $("over").hidden = true; openFile(e.dataTransfer.files[0]); });
  for (const b of document.querySelectorAll("[data-back]")) b.addEventListener("click", () => { step("start"); openSample(sample); });

  /* ---- step 2: what the columns mean ---- */
  function showSetup() {
    $("file-name").textContent = survey.name;
    $("file-size").textContent = `${plural(survey.n_rows, "row")}, ${plural(survey.columns.length, "column")}. Check these guesses.`;
    $("fields").replaceChildren(...ROLES.map(([key, label, help]) => {
      const pick = h("select", { id: key, "aria-describedby": key + "-help" }, h("option", { value: "" }, "Not in this file"), survey.columns.map((c) => h("option", { value: c.name }, c.name)));
      pick.value = survey.hints[key] || "";
      const hint = h("small", { id: key + "-help" });
      const describeColumn = () => {
        const c = survey.columns.find((x) => x.name === pick.value);
        hint.textContent = c ? `such as ${c.sample.join(", ")}` : help;
      };
      pick.addEventListener("change", () => { describeColumn(); if (key === "enumerator_col") preview(); });
      describeColumn();
      return h("div", { class: "field-row" }, h("label", { for: key }, label), pick, hint);
    }));
    $("picks").replaceChildren(...LISTS.map(([key, label, fits]) => {
      const columns = survey.columns.filter(fits), chosen = new Set(survey.hints[key]);
      return h("fieldset", { class: "picks" }, h("legend", null, label), h("div", null, columns.length ? columns.map((c) => h("label", null, h("input", { type: "checkbox", name: key, value: c.name, checked: chosen.has(c.name) }), c.name)) : "No suitable columns in this file."));
    }));
    fixedRules = survey.rules;
    $("rules").replaceChildren(...fixedRules.map((r) => h("p", null, r.description)));
    step("setup");
    $("file-name").focus({ preventScroll: true });
    preview();
  }
  async function preview() {
    const column = $("enumerator_col").value, asked = survey;
    let groups = [];
    if (column) try { groups = [{ title: "Interviewer", ...JSON.parse(await python("group_rows", column)) }]; } catch { /* the view stays ungrouped */ }
    if (survey !== asked || running || $("panel").dataset.step !== "setup" || $("enumerator_col").value !== column) return;
    caption(survey.name, `${plural(survey.n_rows, "row")}, not checked yet`, groups.length ? `Grouped by ${column}.` : "Say which column holds the interviewer and the rows will group by it.");
    $("dock").replaceChildren();
    $("card").hidden = true;
    layout();
    draw({ n: survey.n_rows, groups }, false);
  }
  $("add-rule").addEventListener("click", () => {
    const op = h("select", { "aria-label": "Condition" }, OPS.map(([v, t]) => h("option", { value: v }, t)));
    const value = h("input", { type: "text", "aria-label": "Value", placeholder: "e.g. 0" });
    const other = h("select", { "aria-label": "Column to compare with", hidden: true }, survey.columns.map((c) => h("option", null, c.name)));
    op.addEventListener("change", () => { value.hidden = ["not_null", "lt"].includes(op.value); other.hidden = op.value !== "lt"; value.placeholder = op.value === "between" ? "e.g. 0 to 24" : "e.g. 0"; });
    const row = h("div", { class: "rule" }, h("select", { "aria-label": "Column" }, survey.columns.map((c) => h("option", null, c.name))), op, value, other, h("button", { type: "button", class: "link", onclick: () => row.remove() }, "Remove"));
    $("rules").append(row);
    row.firstElementChild.focus();
  });
  function readRules() {
    const scalar = (t) => t.trim() !== "" && Number.isFinite(Number(t)) ? Number(t) : t.trim();
    return [...document.querySelectorAll(".rule")].map((row, i) => {
      const [column, op, other] = [...row.querySelectorAll("select")].map((x) => x.value), text = op === "lt" ? other : row.querySelector("input").value;
      const words = OPS.find((o) => o[0] === op)[1], rule = { name: `rule_${i + 1}`, column, op, description: `${column} ${words}${op === "not_null" ? "" : " " + text}` };
      if (op === "not_null") return rule;
      if (op === "lt") return { ...rule, compare_col: other };
      if (!text.trim()) throw new Error(`Give a value for the rule on ${column}, or remove it.`);
      if (op === "between") {
        const ends = (text.match(/-?\d+(\.\d+)?/g) || []).map(Number);
        if (ends.length !== 2) throw new Error(`Write the range for ${column} as two numbers, such as 0 to 24.`);
        rule.value = ends;
      } else {
        rule.value = scalar(text);
        if ((op === "ge" || op === "le") && typeof rule.value !== "number") throw new Error(`The rule on ${column} needs a number.`);
      }
      return rule;
    });
  }

  /* ---- step 3: the rows to check ---- */
  async function run() {
    if (running) return;
    complain(null);
    let config;
    try { config = { rules: [...fixedRules, ...readRules()] }; } catch (e) { return complain(e.message); }
    for (const [key] of ROLES) config[key] = $(key).value || null;
    for (const [key] of LISTS) config[key] = [...document.querySelectorAll(`input[name="${key}"]:checked`)].map((x) => x.value);
    running = true;
    $("run").disabled = true;
    $("run").textContent = "Checking";
    engine("busy", "Running ten checks");
    caption(survey.name, `Checking ${plural(survey.n_rows, "row")}`, "");
    if (field) field.scan();
    const t0 = performance.now();
    try {
      const data = JSON.parse(await python("run", JSON.stringify(config))), took = (performance.now() - t0) / 1000;
      results(data, took);
    } catch (e) {
      complain(`The checks stopped. ${e.message}`);
      running = false;
      preview();
    } finally {
      running = false;
      $("run").disabled = false;
      $("run").textContent = "Check this survey";
      if (!engineFailed) engine("ready", "Python is ready");
    }
  }
  $("step-setup").addEventListener("submit", (e) => { e.preventDefault(); run(); });

  function results(data, took) {
    $("verdict").textContent = R.verdict(data);
    $("timing").textContent = data.n_rows_to_check ? `${plural(data.n_rows_to_check, "row")} to check. It took ${took.toFixed(1)} seconds, on this computer.` : `It took ${took.toFixed(1)} seconds, on this computer.`;
    $("save-csv").disabled = !data.n_rows_to_check;
    step("result");
    showResult(data, survey.live);
    if (wide.matches) $("verdict").focus({ preventScroll: true });
    else scrollTo({ top: 0, behavior: "smooth" });
  }
  $("edit").addEventListener("click", () => { step("setup"); $("report").hidden = true; preview(); });
  function save(text, name, type) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    h("a", { href: url, download: name }).click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
  const slug = () => survey.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "survey";
  $("save-html").addEventListener("click", async () => save(await python("export_html"), `${slug()}-audit.html`, "text/html"));
  $("save-csv").addEventListener("click", async () => save("\ufeff" + await python("export_flagged_csv"), `${slug()}-rows-to-check.csv`, "text/csv"));

  /* ---- begin ---- */
  $("panel").dataset.step = "start";
  const first = openSample("careless");
  import("/assets/field.js").then(async ({ createField }) => {
    field = createField($("field"), { onHover: hover, onPick: pick });
    await Promise.all([first, document.fonts.ready]);
    layout();
    if (shown && !$("step-start").hidden) showResult(shown.data, shown.live);
  }).catch(() => { $("stage").classList.add("flat"); if (shown) describe(); });
  new ResizeObserver(layout).observe($("panel"));
  addEventListener("resize", layout);
  fetch("/data/validation.json").then((r) => r.json()).then((v) => { $("far").textContent = `${num(100 * v.false_alarms.now.any_check["1000"])}%`; }).catch(() => {});
})();
