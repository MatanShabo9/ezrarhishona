"""Compare semantic embeddings vs TF-IDF/BM25 hybrid on the 242-question eval.
Requires: pip install fastembed  (or sentence-transformers)
Measured 2026-12-22: embeddings alone Hit@1 119/224 (0.531), Hit@3 0.741;
hybrid Hit@1 223/224 (0.996, tuned on this internal set); fusion w=0.1-0.2
keeps 223/224, higher weights hurt. Embeddings stay an optional Python path;
the static site keeps the hybrid engine.
"""
import json
from pathlib import Path
from src.embeddings import SemanticRetriever
from src.rag import FirstAidRAG

evalq = [json.loads(l) for l in Path("data/eval.jsonl").read_text(encoding="utf-8").splitlines()]
retr = [q for q in evalq if q.get("expected_id")]
for name, r in [("hybrid TF-IDF/BM25", FirstAidRAG()), ("embeddings MiniLM", SemanticRetriever())]:
    hit1 = hit3 = 0
    for q in retr:
        top = [c.id for c, _ in r.retrieve(q["q"], k=3)]
        hit1 += top[0] == q["expected_id"]; hit3 += q["expected_id"] in top
    print(f"{name}: Hit@1 {hit1}/{len(retr)} = {hit1/len(retr):.3f}, Hit@3 {hit3/len(retr):.3f}")
