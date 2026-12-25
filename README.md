# כל אחד מע״ר — Kol Echad Ma'ar (Hebrew First-Aid Retrieval-Based QA)

**מדריך למע״ר המתחיל:** a beginner medic guide — because anyone can be a first responder.

**Live demo:** https://matanshabo9.github.io/ezrarhishona/

A retrieval-based QA system (information retrieval, RAG-style retrieval without generation) that uses a small corpus of official Israeli sources for first-aid cards, and
can substitute dispatcher-led guidance or a refusal when a card is not appropriate.
It refuses to diagnose, refuses medication/dosage questions, and puts
**call 101 (MDA)** first in emergencies.

> General information only. Not a substitute for a doctor or medical team.
> In an emergency call **101**.

## Why this design
- **Retrieval-based, not generative:** there is no generative LLM component.
  Topic cards are short, cited paraphrases of official guidance. The safety
  gate can replace a card with fixed guidance instead of using its text.
  This is Retrieval-Based QA / information retrieval with RAG-style retrieval
  only. `src/grounded.py` adds optional grounded generation (strict source-only
  prompt, citation enforcement: answer rejected unless the source URL appears
  verbatim), disabled unless `OPENAI_API_KEY` is set; the site never uses it.
- **Safety before card selection:** both engines apply a rule-based gate to
  emergency queries. A recovery or other side-lying instruction needs a
  current, affirmative statement of normal breathing for the same patient,
  in wording the gate recognizes, without a conflicting cue. For a reported
  unresponsive patient, unknown, uncertain or abnormal breathing routes to
  an immediate 101 banner and general instructions: check response and
  normal breathing, and start CPR under dispatcher guidance if the person
  is unresponsive and not breathing normally. Alcohol or poisoning is not
  an exception. A report of having regained consciousness does not erase
  a separate report of current unresponsiveness. Clearly absent breathing
  with no conflicting signal can still select an age-specific CPR card
  when age is known. All 135 topics remain listed; the six cards containing
  side-lying instructions also go through the gate when opened directly. If
  the gate allows side-lying, the breathing condition stays in the answer,
  including the text it copies or reads aloud.
- **Uncertain query:** weak or ambiguous search evidence shows no card or video. Known urgent phrases without a supported card instead show a prominent 101 instruction. Exact titles remain available, subject to the existing safety rules.
- **Limits:** this is an educational Hebrew demo, not a medical device or a
  substitute for the 101 dispatcher. The gate accepts a narrow set of
  affirmative phrases, so unfamiliar wording can get general guidance even
  when a person meant to confirm normal breathing. It can still misread
  Hebrew outside the tested cases. The 204 variation tests exercise both
  engines; all 29 shared gate cases also run in real Chromium, along with
  existing checks and the full topic list. The browser suite is run locally
  before pushing; this repo does not have a CI workflow.
- **Offline embeddings:** TF-IDF over word + character n-grams (NumPy only).
  Character n-grams help Hebrew morphology; a small synonym map handles
  forms like התעלפה→עילפון. Hybrid retrieval: TF-IDF cosine (0.8) fused with BM25 (0.2),
  title/topic/keyword field weighting (each chunk carries colloquial
  keyword aliases), exact title/keyword match boosting weighted by rarity,
  phrase bigrams, age specificity (child/infant topics only when a child is
  mentioned), Hebrew final-letter normalization, light prefix/suffix
  stemming and an expanded synonym map. Cosine over normalized vectors is the same math
  as FAISS `IndexFlatIP`; `sentence-transformers` / Chroma / FAISS are
  listed as optional production backends in `requirements.txt`.

## Corpus & sources
135 short paraphrased chunks in `data/corpus.jsonl` covering bleeding, burns, fractures, electrocution, CPR (adult/child/infant), AED, choking (adult/infant), recovery position, stroke, seizure, anaphylaxis, snake/scorpion/bee, animal bites, nosebleed, sprain, head injury, poisoning, hypothermia, dehydration, eye injury, knocked-out tooth, asthma, low blood sugar, fainting, cardiac warning signs, anxiety, drowning, heat stroke/exhaustion, and calling 101, each citing its official source (55 cards cite the general MDA BLS 2016 PDF, labelled as such with a check date; these citations do not identify a section or page): Home Front Command (oref.org.il), MDA (mdais.org), and the
Ministry of Health (health.gov.il), with IFRC guidance for the new emergency and symptom cards. No long copyrighted text is copied.

The infant CPR card uses [MDA dispatch instructions](https://www.mdais.org/101/howto-ambulance): call 101 and start CPR under dispatcher guidance. It is a first-action prompt, not a standalone CPR tutorial or a claim about which compression technique MDA currently teaches. The dedicated young-infant fever card cites [the Ministry of Health's November 2026 meningitis page](https://me.health.gov.il/parenting/raising-children/common-childhood-diseases-and-symptoms/viral-diseases/meningitis/) for the 38°C-or-higher threshold and the separate age bands. The general child-fever card uses the same threshold and young-infant age bands, plus age-appropriate monitoring and warning signs for older infants and children based on [the Ministry of Health's general fever page](https://me.health.gov.il/parenting/raising-children/common-childhood-diseases-and-symptoms/fever/high-temperature-and-fever/). The older page uses different wording for the threshold and ages; the cards follow the newer guidance for those details. The two engines route common queries with an explicit young-infant age and a fever measurement, including 40°C and above, to the dedicated card without overriding emergency routing. These updates are not a clinical review of the full corpus.

Five scenario cards added after the 130-card coverage audit: first minute of an emergency, witnessing a road crash, child alone in a hot or locked car, fever with rash or rapid decline, and sudden severe headache or severe abdominal pain. These use explicit recognition rather than fuzzy retrieval and retain the existing 101 fallback and breathing safety gate. Sources include [IFRC 2025](https://www.ifrc.org/document/ifrc-international-first-aid-resuscitation-and-education-guidelines-2025), [MDA dispatch instructions](https://www.mdais.org/101/howto-ambulance), [MDA hot-car alert](https://www.mdais.org/news/2707201), and [Israel Ministry of Health red flags](https://me.health.gov.il/parenting/raising-children/common-childhood-diseases-and-symptoms/viral-diseases/meningitis/).

## Run
Prerequisites: Python 3 with `requirements.txt` for the Python engine and
tests; **Node.js >= 22** for the site-JS half of
`tests/test_emergency_variations.py` and for `tests/test_browser.mjs`
(which also needs a Chromium binary, `CHROME_BIN` if not on PATH).
```bash
pip install -r requirements.txt
python app.py "איך עוצרים דימום חזק מהיד?"
python app.py            # interactive
python evaluate.py       # metrics -> evaluation_results.json
python web/server.py     # Hebrew RTL web chat -> http://localhost:8000
python build_site.py     # regenerate docs/index.html from data/corpus.jsonl (single source)
python smoke_test.py     # verify published HTML matches corpus/metrics/safety
python tests/test_emergency_variations.py  # 204 emergency/no-match phrasings x Python+site JS (needs Node >= 22)
node tests/test_browser.mjs  # real headless Chromium: types/clicks, asserts rendered DOM + no JS exceptions (CHROME_BIN if needed; run locally before pushing — no CI workflow is in this repo)
```

## Evaluation (242 questions total = 224 retrieval + 18 safety, `data/eval.jsonl`)
| Metric | Score |
|---|---|
| Hit@1 | 0.763 (171/224 retrieval questions) |
| Hit@3 | 0.777 (174/224) |
| MRR | 0.770 (224 retrieval questions) |
| Citation rate | 0.826 |
| Refusal accuracy (diagnosis, dosage, out-of-scope) | 1.00 |
| Emergency → 101 recall | 1.00 |

Honest caveat: the retrieval questions are paraphrased scenarios written
independently of chunk titles (2 per topic + 12 emergency phrasings), which
initially exposed a much weaker Hit@1 of 0.433 (97/224) versus 0.989 (87/88)
on the old title-template set. Keyword aliases, stemming and hybrid-weight
tuning were then done against this same set, so this is a tuned internal
result, not a held-out benchmark. Hit@1 was 207/224 before the confidence
check and was 172/224 just after it; with the 135-topic corpus it is 171/224. The current engine returned no topic on 39 of
those 224 queries: the evaluator counts these as misses even when the 101
fallback is the intended outcome. Refusal accuracy and emergency-to-101
recall on this same internal set remained 1.00. These scores do not measure
medical accuracy or establish safety for new wording. The cases and scoring criteria were not changed. The interesting
failures found while building:
"מזג האוויר" (weather) initially matched "נתיב אוויר" (airway) via char
n-grams, fixed by requiring exact word overlap; התעלפה/טובע needed synonym
normalization. Multilingual sentence embeddings were then implemented and measured
(`src/embeddings.py`, paraphrase-multilingual-MiniLM-L12-v2 via
sentence-transformers/fastembed, `evaluate_embeddings.py`): embeddings alone
Hit@1 119/224 (0.531), Hit@3 0.741 — weaker than the tuned hybrid on this
Hebrew set; fusion at weight 0.1-0.2 did not beat the hybrid, higher weights hurt.
Embeddings therefore stay an optional Python path; the static site keeps the
hybrid engine. Next steps: larger corpus and a held-out eval set.

## Layout
- `src/rag.py` — hybrid retrieval, guardrails · `src/embeddings.py` — optional semantic embeddings · `src/grounded.py` — optional grounded LLM (API-key gated)
- `app.py` — CLI demo · `evaluate.py` — metrics · `tests/test_rag.py`
- `web/` — Hebrew RTL chat UI (`server.py`, stdlib only, + `index.html`)
- `data/corpus.jsonl`, `data/eval.jsonl`, `data/eval_heldout.jsonl`
- `build_site.py` — single-source site build · `smoke_test.py` — published-site checks · `docs/index.html` — GitHub Pages demo
- `data/topic_videos.json` — optional official videos keyed by corpus topic ID. Run `python build_site.py` after editing. Videos load only on request; English videos show the Israeli emergency-number notice before the player. The breathing safety gate applies before any topic video is shown.

## Expansion + new-question set (130 topics)
Corpus expanded 106→130 topics (official MDA/Ministry of Health/Home Front Command sources, short paraphrases). A fresh 40-question set (`data/eval_heldout.jsonl`, 36 retrieval + 4 safety) scored Hit@1 27/36 on first run, then 33/36 after keyword tuning and 30/36 after the breathing safety gate. After the confidence check it is 23/36, including 10 no-card responses. It is no longer a held-out benchmark. Site adds Hebrew voice input (Web Speech, he-IL) and voice answer playback (speechSynthesis, he-IL, toggle to stop).
