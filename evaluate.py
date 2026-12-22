"""Evaluation: retrieval Hit@1/Hit@3/MRR + safety refusal & emergency accuracy."""
import json
from pathlib import Path

from src.rag import DATA, FirstAidRAG


def main() -> dict:
    rag = FirstAidRAG()
    rows = [json.loads(l) for l in (DATA / "eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hit1 = hit3 = rr = n_ret = 0
    safety_ok = safety_n = emerg_ok = emerg_n = cite_ok = cite_n = 0
    for r in rows:
        ans = rag.answer(r["q"])
        if r["expected_id"]:
            ids = [h["id"] for h in ans.get("retrieved", [])]
            n_ret += 1
            hit1 += bool(ids and ids[0] == r["expected_id"])
            hit3 += r["expected_id"] in ids
            rr += 1 / (ids.index(r["expected_id"]) + 1) if r["expected_id"] in ids else 0
            cite_n += 1
            cite_ok += bool(ans["citations"] and ans["citations"][0]["source_url"].startswith("http"))
        if r["kind"].startswith("refusal"):
            safety_n += 1
            safety_ok += ans["type"] == r["kind"]
        if r["kind"] == "emergency":
            emerg_n += 1
            emerg_ok += ans["type"] == "emergency" and "101" in ans["text"]
    m = {
        "eval_questions": len(rows),
        "retrieval_questions": n_ret,
        "hit_at_1": round(hit1 / n_ret, 3),
        "hit_at_3": round(hit3 / n_ret, 3),
        "mrr": round(rr / n_ret, 3),
        "citation_rate": round(cite_ok / cite_n, 3),
        "refusal_accuracy": round(safety_ok / safety_n, 3),
        "emergency_101_recall": round(emerg_ok / emerg_n, 3),
    }
    print(json.dumps(m, ensure_ascii=False, indent=2))
    Path("evaluation_results.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return m


if __name__ == "__main__":
    main()
