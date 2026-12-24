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
videos = json.loads((ROOT / "data/topic_videos.json").read_text(encoding="utf-8"))
unknown_ids = videos.keys() - {card["id"] for card in corpus}
assert not unknown_ids, f"Unknown topic video IDs: {sorted(unknown_ids)}"
from urllib.parse import urlsplit
for topic, video in videos.items():
    assert video["lang"] in {"he", "en"} and video["publisher"], topic
    assert urlsplit(video["source"]).scheme == "https", topic
    assert ("id" in video) != ("watch" in video), topic
    if "id" in video:
        assert re.fullmatch(r"[A-Za-z0-9_-]{11}", video["id"]), topic
        for key in ("start", "end"):
            if key in video:
                assert type(video[key]) is int and video[key] > 0, topic
        if video.get("clipOnly"):
            assert video["start"] < video["end"], topic
    else:
        watch = urlsplit(video["watch"])
        assert watch.scheme == "https" and watch.netloc == "he.hadassah.org.il", topic
        embed = urlsplit(video["embed"])
        assert embed.scheme == "https" and embed.netloc == "customer-ryjuybdi07kxxunu.cloudflarestream.com", topic
        assert re.fullmatch(r"/([a-f0-9]{32})/\1/iframe", embed.path) and not embed.query and not embed.fragment, topic
# Escape '<' before serializing data into an HTML script element.
encoded_videos = json.dumps(videos, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
html, n = re.subn(r"^const TOPIC_VIDEOS=.*;$", lambda _: "const TOPIC_VIDEOS=" + encoded_videos + ";", html, count=1, flags=re.M)
assert n == 1, "TOPIC_VIDEOS definition not found"
# EMERG_IDS mirrors src.rag.EMERGENCY_IDS; inject it so the site JS can
# never reference an undefined set (that broke every answer once).
import sys
sys.path.insert(0, str(ROOT))
from src.rag import BREATHING_SAFETY, EMERGENCY_IDS, QUERY_SAFETY
html, n = re.subn(r"const EMERG_IDS=new Set\(\[.*?\]\);",
                  "const EMERG_IDS=new Set(" + json.dumps(sorted(EMERGENCY_IDS), ensure_ascii=False) + ");",
                  html, count=1, flags=re.S)
assert n == 1, "EMERG_IDS definition not found"
# Inject the same safety grammar and dispatcher wording used by Python.
html, n = re.subn(r"^const BREATHING_SAFETY=.*;$",
                  lambda _: "const BREATHING_SAFETY=" + json.dumps(BREATHING_SAFETY, ensure_ascii=False) + ";",
                  html, count=1, flags=re.M)
assert n == 1, "BREATHING_SAFETY definition not found"
query_safety = json.dumps(QUERY_SAFETY, ensure_ascii=False).replace("<", "\\u003c")
html, n = re.subn(r"^const QUERY_SAFETY=.*;$", lambda _: "const QUERY_SAFETY=" + query_safety + ";",
                  html, count=1, flags=re.M)
assert n == 1, "QUERY_SAFETY definition not found"
assert set(QUERY_SAFETY["scenarioRoutes"]) <= {card["id"] for card in corpus}, "Missing scenario card"
count = len(corpus)
html = re.sub(r"\b\d+ נושאים", f"{count} נושאים", html)
html = re.sub(r"\b\d+ נושאי", f"{count} נושאי", html)
html_path.write_text(html, encoding="utf-8")
print(f"built docs/index.html with {count} topics from data/corpus.jsonl")
