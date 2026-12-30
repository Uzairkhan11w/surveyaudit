"""Assemble everything the website needs from the package: run after any code change.

    python scripts/build_site.py

Writes the wheel the browser tool installs, the shared report files, the sample surveys
and the accuracy figures. The labour force survey report comes from
examples/audit_real_plfs.py, because it needs the survey itself.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import surveyaudit
from surveyaudit import browser

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
FONT = "/assets/fonts.css"


SOURCE = (
    '<p class="sa sa-source">Data: Periodic Labour Force Survey 2024, Ministry of Statistics and '
    "Programme Implementation, Government of India, from the "
    '<a href="https://github.com/Vonter/india-plf-survey">open release by Vonter</a> '
    "(Open Database Licence). Unweighted counts.</p>"
)


INTRO = (
    '<p class="sa sa-intro">Every year the Government of India asks hundreds of thousands of '
    "people about their work. The answers are public, so we ran the tool on the 2024 file. "
    "This is what it found.</p>"
)


def host(path: Path, intro: str = "", source: str = "") -> None:
    """Give a hosted report the site's typeface and a way back. Downloads stay offline."""
    page = path.read_text(encoding="utf-8")
    if FONT in page:
        return
    page = page.replace("</head>", f'<link rel="stylesheet" href="{FONT}">\n</head>', 1)
    page = page.replace(
        "<main", '<p class="sa-home"><a href="/">surveyaudit</a></p>\n' + intro + "\n<main", 1
    )
    page = page.replace("</main>", f"</main>\n{source}", 1)
    path.write_text(page, encoding="utf-8")


def main() -> None:
    (SITE / "py").mkdir(exist_ok=True)
    (SITE / "data").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-m", "build", "--wheel", "--no-isolation", "-o", tmp, str(ROOT)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        wheel = next(Path(tmp).glob("*.whl"))
        for old in (SITE / "py").glob("surveyaudit-*.whl"):
            old.unlink()
        shutil.copy(wheel, SITE / "py" / wheel.name)
    if f'"/py/{wheel.name}"' not in (SITE / "assets" / "worker.js").read_text(encoding="utf-8"):
        sys.exit(f"site/assets/worker.js must point to /py/{wheel.name}")

    web = ROOT / "src" / "surveyaudit" / "web"
    for name in ("report.css", "report.js"):
        shutil.copy(web / name, SITE / "assets" / name)

    for kind in browser.SAMPLES:
        info = json.loads(browser.load_sample(kind))
        checked = browser.run(json.dumps({**info["hints"], "rules": info["rules"]}))
        (SITE / "data" / f"sample-{kind}.json").write_text(checked, encoding="utf-8")
        if kind == "messy":
            (SITE / "demo-report.html").write_text(browser.export_html(), encoding="utf-8")
    host(SITE / "demo-report.html")
    host(SITE / "plfs-2024-report.html", INTRO, SOURCE)

    results = json.loads((ROOT / "validation" / "results.json").read_text(encoding="utf-8"))
    checked = json.loads((ROOT / "validation" / "cross_check.json").read_text(encoding="utf-8"))
    summary = {
        "reps": results["reps"],
        "false_alarms": {"now": results["false_alarms"]["now"]},
        "detection": results["detection"],
        "cross_check": {"total": len(checked), "agree": sum(r["agrees"] for r in checked)},
    }
    if summary["cross_check"]["agree"] != summary["cross_check"]["total"]:
        sys.exit("The R cross-check has disagreements. Fix those before publishing.")
    (SITE / "data" / "validation.json").write_text(json.dumps(summary), encoding="utf-8")
    print(f"Built site/ for surveyaudit {surveyaudit.__version__} ({wheel.name})")


if __name__ == "__main__":
    main()
