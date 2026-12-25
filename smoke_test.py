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
metrics = json.loads((ROOT / "evaluation_results.json").read_text(encoding="utf-8"))
questions = metrics["retrieval_questions"]
hit = metrics["hit_at_1"]
metric_label = f"{hit:.3f} ({hit:.1%}), כלומר {round(questions * hit)}/{questions}"
checks = {
    "site topic count == corpus": len(site) == len(corpus),
    "site corpus exactly matches": site == corpus,
    "count text matches": f"{len(corpus)} נושאים" in html,
    "internal metric matches evaluation results": metric_label in html,
    "patient-bound distress detector": "detectDistress" in html and "patients" in html and "patientText" in html,
    "recovery not CPR when breathing": "recovery-1" in html and "חסרת הכרה" not in html.split("recovery-1")[0][-200:],
    "emergency banner all paths": "emergBanner" in html,
    "menu button present": 'id="menuBtn"' in html,
    "repo link present": "github.com/MatanShabo9/ezrarhishona" in html,
    "infant fever in site": any(c["id"] == "infant-fever-young" for c in site),
    "negation handling": "negAbility" in html and "לא זוהתה מצוקה נשימתית" in html,
    "emergency ids banner": "const EMERG_IDS=new Set(" in html and "EMERG_IDS.has(" in html,
    "no age guess penalty": "score-=0.15" in html,
    "fever-child cites newer MOH guidance": any(c["id"] == "fever-child" and c["source_url"].endswith("/viral-diseases/meningitis/") for c in site),
    "scroll-margin mobile": "scroll-margin-top" in html,
    "aria-expanded reset": 'menuBtn").setAttribute("aria-expanded","false")' in html,
    "air-intake concepts": "INTAKE" in html and "לקחת" in html,
    "generic dispatcher guidance": "מצוקה נשימתית — הנחיה כללית" in html and "dispatcherBody" in html,
    "absent breathing check-first": "בדקו מיד אם האדם מגיב" in html,
    "abnormal breathing fallback": "abnormal" in html and "נשימות גסיסה" in html,
    "severe bleeding banner": "severeBleeding" in html,
    "central recovery gate": "clearlyNormalBreathing" in html and "breathingGate" in html,
    "320px header wrap": "@media(max-width:480px)" in html and "flex-wrap:wrap" in html,
}
for name, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + name)
sys.exit(0 if all(checks.values()) else 1)
