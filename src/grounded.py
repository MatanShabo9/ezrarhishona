"""Optional grounded generation: LLM answers ONLY from retrieved chunks.

Disabled unless OPENAI_API_KEY is set. Citation enforcement: the generated
answer must contain the retrieved source URL, otherwise it is rejected and
the extractive answer is returned instead. Never used on the static site.
"""
from __future__ import annotations
import os
from .rag import Chunk, build_llm_prompt

def grounded_answer(question: str, hits: list[tuple[Chunk, float]]) -> dict | None:
    """Return {'text', 'citations'} or None if disabled / citation check fails."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key or not hits:
        return None
    import urllib.request, json
    prompt = build_llm_prompt(question, hits)
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps({"model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                         "messages": [{"role": "user", "content": prompt}],
                         "temperature": 0}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    # Citation enforcement: source URL of top chunk must appear verbatim.
    if hits[0][0].source_url not in text:
        return None
    return {"text": text, "citations": [{"title": c.title, "source_name": c.source_name,
                                          "source_url": c.source_url} for c, _ in hits]}
