/* Runs the surveyaudit Python package inside the browser. */
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const WHEEL = "/py/surveyaudit-0.2.0-py3-none-any.whl";
const say = (text) => postMessage({ progress: text });
let bridge;

const ready = (async () => {
  say("Starting Python");
  const [py, wheel] = await Promise.all([
    loadPyodide(),
    fetch(WHEEL).then((r) => { if (!r.ok) throw new Error("The audit code could not be downloaded."); return r.arrayBuffer(); }),
  ]);
  say("Loading statistics tools");
  await py.loadPackage(["numpy", "pandas", "scipy"], { messageCallback: () => {} });
  say("Almost ready");
  py.unpackArchive(wheel, "wheel");
  py.runPython("import warnings; warnings.filterwarnings('ignore')");
  bridge = py.pyimport("surveyaudit.browser");
  postMessage({ ready: true });
  return py;
})();
// Only the missing-answers check needs scikit-learn, so it arrives while the visitor picks columns.
const complete = ready.then((py) => py.loadPackage("scikit-learn", { messageCallback: () => {} }));
ready.catch((e) => postMessage({ failed: String(e.message || e) }));
complete.catch(() => {});

onmessage = async ({ data: { id, call, args } }) => {
  try {
    const py = await ready;
    if (call === "run") await complete;
    postMessage({ id, result: bridge[call](...args.map((a) => a instanceof Uint8Array ? py.toPy(a) : a)) });
  } catch (e) {
    // A ValueError is written for the visitor. Anything else is a bug, so say so.
    const [, kind, text] = String(e.message || e).match(/\n([\w.]*(?:Error|Exception)): ([\s\S]*)$/) || [null, "Error", String(e.message || e)];
    postMessage({ id, error: kind === "ValueError" ? text.trim() : `This looks like a bug in surveyaudit (${kind}: ${text.trim().slice(0, 200)}). Please report it on GitHub.` });
  }
};
