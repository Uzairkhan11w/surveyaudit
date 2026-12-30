/* Accuracy figures. All numbers come from validation/results.json. */
(function () {
  "use strict";
  const { h, num, columns } = window.SurveyReport, $ = (id) => document.getElementById(id);
  const pct = (v) => `${num(100 * v, 100 * v < 10 ? 1 : 0)}%`;
  const NAMES = {
    age_heaping: "Rounded ages", rogue_interviewer: "A careless interviewer", copy: "Cloned interviews", near_copy: "Clones with an answer or two changed",
    duplicate_id: "Repeated IDs", rushed: "Rushed interviews", straightline: "Same answer throughout", impossible_answer: "Impossible answers",
    hidden_code: "-99 typed as a number", selective_refusal: "Refusals that follow a pattern", huge_weight: "Runaway weights",
  };
  fetch("/data/validation.json").then((r) => r.json()).then((d) => {
    const any = d.false_alarms.now.any_check, agree = d.cross_check;
    $("accuracy-text").append(` Each size below is ${d.reps} surveys. Separately, ${agree.agree} of ${agree.total} statistics match an independent calculation in R. `, h("a", { href: "https://github.com/Uzairkhan11w/surveyaudit/tree/main/validation" }, "Run the tests yourself"), ".");
    $("alarms").append(columns(Object.entries(any).map(([n, v]) => ({ n, v: 100 * v })), {
      height: 280, maxBar: 24, unit: "%", value: (r) => r.v, hot: () => false, tick: (r) => num(r.n, 0), callouts: () => Object.values(any).map((v, i) => [i, `${num(100 * v)}%`]), tip: (r) => [`${num(r.n, 0)} interviews`, `${num(r.v)}% of honest surveys flagged`], label: "False alarm rate by number of interviews" }));
    $("catch").append(...d.detection.map((r) => h("tr", null, h("td", null, `${NAMES[r.defect]} (${r.dose})`), h("td", null, pct(r.alarm_rate)))));
  }).catch(() => { $("alarms").textContent = "The figures could not be loaded. Reload the page to try again."; });
})();
