"""Smoke test: published HTML must match corpus + key safety/metric strings.
Run: python smoke_test.py   (exit 1 on failure)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
corpus = [json.loads(l) for l in (ROOT / "data/corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
m = re.search(r"const CORPUS = (\[.*?\]);", html, re.S)
site = json.loads(m.group(1)) if m else []
checks = {
    "site topic count == corpus": len(site) == len(corpus),
    "site ids == corpus ids": [c["id"] for c in site] == [c["id"] for c in corpus],
    "count text matches": f"{len(corpus)} נושאים" in html,
    "metric 0.969 not 0.996": "0.969" in html and "0.996" not in html,
    "patient-bound distress detector": "detectDistress" in html and "patients" in html and "patientText" in html,
    "recovery not CPR when breathing": "recovery-1" in html and "חסרת הכרה" not in html.split("recovery-1")[0][-200:],
    "emergency banner all paths": "emergBanner" in html,
    "menu button present": 'id="menuBtn"' in html,
    "repo link present": "github.com/MatanShabo9/ezrarhishona" in html,
    "infant fever in site": any(c["id"] == "infant-fever-young" for c in site),
    "negation handling": "negAbility" in html and "לא זוהתה מצוקה נשימתית" in html,
    "emergency ids banner": "const EMERG_IDS=new Set(" in html and "EMERG_IDS.has(" in html,
    "no age guess penalty": "score-=0.15" in html,
    "fever-child source fixed": any(c["id"]=="fever-child" and "high-temperature-and-fever" in c["source_url"] for c in site),
    "scroll-margin mobile": "scroll-margin-top" in html,
    "aria-expanded reset": 'menuBtn").setAttribute("aria-expanded","false")' in html,
    "air-intake concepts": "INTAKE" in html and "לקחת" in html,
    "generic guidance no age guess": "מצוקה נשימתית — הנחיה כללית" in html and "הגיל לא צוין" in html,
    "absent breathing check-first": "בדקו מיד אם האדם מגיב" in html,
    "agonal gate not recovery": "abnormal" in html and "נשימת גסיסה" in html,
    "severe bleeding banner": "severeBleeding" in html,
    "recovery gate explicit normal only": "explicitNormal" in html and "RECOVERY GATE" in html,
    "320px header wrap": "@media(max-width:480px)" in html and "flex-wrap:wrap" in html,
}
for name, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + name)
sys.exit(0 if all(checks.values()) else 1)
