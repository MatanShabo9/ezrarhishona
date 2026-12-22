# כל אחד מע״ר — Kol Echad Ma'ar (Hebrew First-Aid RAG)

**מדריך למע״ר המתחיל:** a beginner medic guide — because anyone can be a first responder.

**Live demo:** https://muse.ai/s/kl-khd-m-r-xgc6xuxaxpxqxyxuxsxe/sCkeE5a8TtAdgK7vEkc6eCDLtIsXYKvodCd2U7hHjlI

A retrieval-augmented chatbot that answers first-aid questions **only** from a
small corpus of official Israeli sources, with a citation in every answer.
It refuses to diagnose, refuses medication/dosage questions, and puts
**call 101 (MDA)** first in emergencies.

> General information only. Not a substitute for a doctor or medical team.
> In an emergency call **101**.

## Why this design
- **Grounded, not generative by default:** the answer is the retrieved chunk
  (our own short paraphrase of official guidance) + its source URL, so the
  system cannot invent medical advice. `build_llm_prompt()` in `src/rag.py`
  shows how an LLM would be grounded on the same chunks with the same rules.
- **Safety before retrieval:** emergency keywords → 101 first; diagnosis and
  dosage requests → refusal; low retrieval score / no exact word overlap →
  "not in my sources" refusal instead of a guess.
- **Offline embeddings:** TF-IDF over word + character n-grams (NumPy only).
  Character n-grams help Hebrew morphology; a small synonym map handles
  forms like התעלפה→עילפון. Hybrid retrieval: TF-IDF cosine (0.65) fused with BM25 (0.35),
  title/topic field weighting, Hebrew final-letter normalization and an
  expanded synonym map. Cosine over normalized vectors is the same math
  as FAISS `IndexFlatIP`; `sentence-transformers` / Chroma / FAISS are
  listed as optional production backends in `requirements.txt`.

## Corpus & sources
106 short paraphrased chunks in `data/corpus.jsonl` covering bleeding, burns, fractures, electrocution, CPR (adult/child), AED, choking (adult/infant), recovery position, stroke, seizure, anaphylaxis, snake/scorpion/bee, animal bites, nosebleed, sprain, head injury, poisoning, hypothermia, dehydration, eye injury, knocked-out tooth, asthma, low blood sugar, fainting, cardiac warning signs, anxiety, drowning, heat stroke/exhaustion, and calling 101, each citing its
official source: Home Front Command (oref.org.il), MDA (mdais.org), and the
Ministry of Health (health.gov.il). No long copyrighted text is copied.

## Run
```bash
pip install -r requirements.txt
python app.py "איך עוצרים דימום חזק מהיד?"
python app.py            # interactive
python evaluate.py       # metrics -> evaluation_results.json
python web/server.py     # Hebrew RTL web chat -> http://localhost:8000
```

![Web chat preview](web/preview.png)

## Evaluation (100 questions, `data/eval.jsonl`)
| Metric | Score |
|---|---|
| Hit@1 / Hit@3 / MRR (88 retrieval questions) | 0.989 / 0.989 / 0.989 |
| Citation rate | 1.00 |
| Refusal accuracy (diagnosis, dosage, out-of-scope) | 1.00 |
| Emergency → 101 recall | 1.00 |

Honest caveat: this is a template-generated eval set (questions built from chunk titles) for a 106-chunk corpus,
and the synonym/score threshold were tuned against it — so treat these as a
sanity check, not a benchmark. The interesting failures found while building:
"מזג האוויר" (weather) initially matched "נתיב אוויר" (airway) via char
n-grams, fixed by requiring exact word overlap; התעלפה/טובע needed synonym
normalization. Next steps: larger corpus, multilingual sentence embeddings,
and a held-out eval set written by someone else.

## Layout
- `src/rag.py` — embedder, vector index, guardrails, grounded answering
- `app.py` — CLI demo · `evaluate.py` — metrics · `tests/test_rag.py`
- `web/` — Hebrew RTL chat UI (`server.py`, stdlib only, + `index.html`, `preview.png`)
- `data/corpus.jsonl`, `data/eval.jsonl`
