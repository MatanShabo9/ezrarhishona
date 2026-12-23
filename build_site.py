"""Build docs/index.html corpus from data/corpus.jsonl (single source of truth).

Replaces the CORPUS array and every hard-coded topic count in the page, so the
published site can never drift from the Python corpus again.
Run: python build_site.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
corpus = [json.loads(l) for l in (ROOT / "data/corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
html_path = ROOT / "docs/index.html"
html = html_path.read_text(encoding="utf-8")
html, n = re.subn(r"const CORPUS = \[.*?\];", "const CORPUS = " + json.dumps(corpus, ensure_ascii=False) + ";", html, count=1, flags=re.S)
assert n == 1, "CORPUS array not found"
# EMERG_IDS mirrors src.rag.EMERGENCY_IDS; inject it so the site JS can
# never reference an undefined set (that broke every answer once).
import sys
sys.path.insert(0, str(ROOT))
from src.rag import BREATHING_SAFETY, EMERGENCY_IDS
html, n = re.subn(r"const EMERG_IDS=new Set\(\[.*?\]\);",
                  "const EMERG_IDS=new Set(" + json.dumps(sorted(EMERGENCY_IDS), ensure_ascii=False) + ");",
                  html, count=1, flags=re.S)
assert n == 1, "EMERG_IDS definition not found"
# Inject the same safety grammar and dispatcher wording used by Python.
html, n = re.subn(r"^const BREATHING_SAFETY=.*;$",
                  lambda _: "const BREATHING_SAFETY=" + json.dumps(BREATHING_SAFETY, ensure_ascii=False) + ";",
                  html, count=1, flags=re.M)
assert n == 1, "BREATHING_SAFETY definition not found"
count = len(corpus)
html = re.sub(r"\b\d+ נושאים", f"{count} נושאים", html)
html = re.sub(r"\b\d+ נושאי", f"{count} נושאי", html)
html_path.write_text(html, encoding="utf-8")
print(f"built docs/index.html with {count} topics from data/corpus.jsonl")
