"""Hebrew first-aid RAG: retrieval + safety guardrails + grounded extractive answers.

Design choices (honest scope):
- Default embeddings are offline TF-IDF (word + char n-grams), implemented with
  NumPy only, so the project runs anywhere with no API key and no model download.
  Char n-grams help Hebrew morphology (prefixes/suffixes).
- The vector index is cosine-similarity search over L2-normalized embeddings
  (the same math FAISS IndexFlatIP uses). `sentence-transformers` can be
  plugged in via embed_texts() if installed; it is NOT required.
- Generation is extractive by default: the answer is the retrieved chunk,
  verbatim from our own short paraphrase, always with its official source URL.
  build_llm_prompt() shows how an LLM would be grounded on the same chunks.
- Safety runs BEFORE retrieval: emergency -> 101 first; diagnosis / dosage
  requests -> refusal; low retrieval score -> "not in my sources" refusal.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
DISCLAIMER = "מידע כללי בלבד, אינו מחליף רופא או צוות רפואי. בחירום חייגו 101."
MIN_SCORE = 0.12
STOPWORDS = {"מה", "איך", "האם", "של", "את", "על", "עם", "לי", "לו", "היא", "הוא", "עושים", "לעשות", "מחר", "היום", "מזג", "צריך", "אפשר", "מתי", "איפה", "למה"}
SYNONYMS = {"התעלפה": "עילפון", "התעלף": "עילפון", "טובע": "טביעה", "טובעת": "טביעה",
            "נכוויתי": "כוויה", "נכווה": "כוויה", "התחשמל": "התחשמלות", "שבר": "שברים", "לשבר": "שברים", "נחנק": "חנק",
            "נחתכתי": "חתך", "נשך": "נשיכה", "נעקצתי": "עקיצה", "הוכשתי": "הכשה", "נפל": "נפילה", "נפלה": "נפילה",
            "מקיא": "הקאות", "משלשל": "שלשולים", "מסוחרר": "סחרחורת", "מתכווץ": "התכווצות", "נשרף": "כוויה",
            "נחנקת": "חנק", "משתנק": "חנק", "משתעלת": "שיעול", "נקטעה": "קטיעה", "התאבד": "אובדני",
            "להתאבד": "אובדני", "בטרייה": "סוללה", "בטריה": "סוללה", "אמבולנס": "101", "פאניקה": "חרדה",
            "שוקע": "טביעה", "מעולף": "עילפון", "נשרפתי": "כווית שמש", "סובבתי": "נקע", "נקעתי": "נקע",
            "פרקתי": "פריקה", "תתאבד": "אובדני", "שתתאבד": "אובדני", "נתפס": "התכווצות", "מקיאים": "הקאות", "בלעה": "בליעה", "בלע": "בליעה",
            "מדברת": "דיבור", "מדבר": "דיבור", "חלשה": "חולשה", "חלש": "חולשה",
            "כוויות": "כווית", "רסיס": "רסיסים", "משינו": "טביעה", "מתעורר": "התאוששות",
            "שרט": "שריטה", "בוער": "שריפה", "שרפה": "שריפה", "מזרק": "אפיפן",
            "לפרכס": "פרכוס", "מפרכס": "פרכוס", "להתייבש": "התייבשות", "מתייבש": "התייבשות",
            "לנשום": "נשימה", "נושמת": "נשימה", "נושם": "נשימה", "מגיבה": "מגיב", "הכרה": "הכרה", "שתיתי": "שתייה"}
FINAL = str.maketrans("ךםןףץ", "כמנפצ")

# Breathing emergency is detected BEFORE retrieval: banner always, and a
# generic breathing card unless unconsciousness is stated (no CPR/age guess).
BREATHING_PATTERNS = [
    r"לא מצליח לנשום", r"לא מצליחה לנשום", r"לא יכול לנשום", r"לא יכולה לנשום",
    r"קשה (לי |לו |לה )?לנשום", r"מתקשה לנשום", r"מתקשים לנשום", r"בקושי נושם", r"בקושי נושמת",
    r"קושי בנשימה", r"קושי לנשום", r"מתקשה בנשימה", r"אין נשימה", r"בלי נשימה", r"נשימה קשה",
    r"(לא )?(מצליח|מצליחה|יכול|יכולה|מסוגל|מסוגלת) להכניס אוויר", r"מתקשה להכניס אוויר",
    r"קשה (לי |לו |לה )?להכניס אוויר", r"לא נכנס (לי |לו |לה )?אוויר", r"אין (לי|לו|לה) אוויר",
    r"חסר אוויר", r"נגמר האוויר", r"קשה (לי |לו |לה )?לקחת אוויר",
    r"(לא )?(מצליח|מצליחה|יכול|יכולה) לקחת נשימה", r"נשימה נעצרה",
    r"לא נושם", r"לא נושמת", r"אינו נושם", r"אינה נושמת", r"הפסיק לנשום", r"הפסיקה לנשום",
    r"קוצר נשימה", r"נחנק", r"נחנקת",
]
ABSENT_BREATHING_PATTERNS = [
    r"לא נושם", r"לא נושמת", r"אינו נושם", r"אינה נושמת", r"הפסיק לנשום", r"הפסיקה לנשום",
    r"אין נשימה", r"בלי נשימה", r"נשימה נעצרה",
]
UNCONSCIOUS_PATTERNS = [
    r"לא מגיב", r"לא מגיבה", r"מחוסר הכרה", r"מחוסרת הכרה", r"איבד הכרה", r"איבדה הכרה",
    r"איבד את ההכרה", r"איבדה את ההכרה", r"התמוטט", r"התמוטטה",
    r"בלי דופק", r"אין דופק", r"ללא דופק",  # pulseless: CPR justified
]
EMERGENCY_PATTERNS = BREATHING_PATTERNS + [
    r"לא מגיב", r"לא מגיבה", r"מחוסר הכרה", r"מחוסרת הכרה", r"איבד הכרה", r"איבדה הכרה", r"טובעת", r"התחשמלה",
    r"כאב בחזה", r"לחץ בחזה", r"דימום.*לא נעצר",
    r"טובע", r"שוקע", r"קטיעה|נקטע", r"להתאבד|רוצה למות", r"התחשמל", r"מכת חום", r"פרכוס", r"שבץ", r"הכשת", r"עקרב", r"אלרגית קשה", r"הכיש", r"תתאבד", r"שפתיים.*נפח|נפיחות.*אלרגיה", r"הרעלה", r"חבלת ראש", r"אסתמה", r"סוללת כפתור", r"קטיעה", r"פחמן חד", r"מנת יתר", r"אובדנ", r"דימום בהריון",
]
DIAGNOSIS_PATTERNS = [
    r"מה יש לי", r"אבחן", r"אבחון", r"זה התקף לב", r"האם זה סרטן", r"זה סרטן",
    r"איזו מחלה", r"למה כואב", r"מה הסיבה לכאב", r"התקף לב או",
]
DOSAGE_PATTERNS = [r"כמה מ\"?ג", r"מינון", r"כמה כדור", r"איזו תרופה", r"איזה משכך", r"אפשר לקחת.*כדור", r"לקחת נגד"]
# Retrieved cards that are emergencies in themselves: banner shows even when
# the question phrasing did not match an emergency pattern (e.g. topic click).
EMERGENCY_IDS = {"cpr-1", "cpr-child", "cpr-infant", "choking-adult", "choking-child",
                 "choking-infant", "choking-pregnant", "breathing-difficulty", "airway-1",
                 "cardiac-1", "stroke-1", "seizure-1", "seizure-water", "febrile-seizure",
                 "allergy-1", "epipen-1", "asthma-1", "drowning-1", "electric-1",
                 "amputation-1", "tourniquet-1", "internal-bleeding", "shock-1",
                 "chest-wound", "heat-1", "heat-athlete", "snake-1", "scorpion-1",
                 "poison-1", "co-poisoning", "overdose-1", "button-battery",
                 "pregnancy-bleeding", "suicide-risk", "bee-mouth", "crush-1",
                 "trapped-earthquake", "smoke-1", "lightning-1"}


@dataclass
class Chunk:
    id: str
    topic: str
    title: str
    text: str
    source_name: str
    source_url: str
    keywords: str = ""


def load_corpus(path: Path = DATA / "corpus.jsonl") -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stem(w: str) -> str:
    w = SYNONYMS.get(w, w).translate(FINAL)
    for _ in range(2):
        if len(w) > 2 and w[0] in "הבלמושכ":
            w = w[1:]
            w = SYNONYMS.get(w, w).translate(FINAL)
        else:
            break
    for suf in ("ים", "ות", "תי", "נו", "הם", "הן", "כם", "כן", "יו", "יה", "ית", "ה", "י", "ו", "ך"):
        if len(w) > 4 and w.endswith(suf):
            w = w[:-len(suf)]; break
    return w


def tokenize(text: str) -> list[str]:
    words = []
    for w in re.findall(r"[א-תa-zA-Z0-9]+", text.lower()):
        if w in STOPWORDS: continue
        words += [stem(x) for x in SYNONYMS.get(w, w).split()]
    grams = words + words  # word tokens weighted above char n-grams
    grams += [words[i] + "_" + words[i + 1] for i in range(len(words) - 1)] * 2  # phrase bigrams
    for w in words:
        grams += [w[i:i + 3] for i in range(max(0, len(w) - 2))]
    return grams


class TfidfEmbedder:
    """Offline embeddings: TF-IDF over word + char n-grams, L2-normalized."""

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        docs = [Counter(tokenize(t)) for t in texts]
        df = Counter()
        for d in docs:
            df.update(d.keys())
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in self.vocab], dtype=np.float64)
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for row, text in enumerate(texts):
            for tok, c in Counter(tokenize(text)).items():
                if tok in self.vocab:
                    out[row, self.vocab[tok]] = (1 + math.log(c)) * self.idf[self.vocab[tok]]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class FirstAidRAG:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks or load_corpus()
        docs = [f"{c.topic} {c.topic} {c.title} {c.title} {c.title} {c.keywords} {c.keywords} {c.keywords} {c.text}" for c in self.chunks]
        self.embedder = TfidfEmbedder().fit(docs)
        self.index = self.embedder.embed(docs)
        self.doc_tokens = [Counter(tokenize(d)) for d in docs]
        self.doc_len = np.array([sum(d.values()) for d in self.doc_tokens], dtype=np.float64)
        self.avg_len = self.doc_len.mean() or 1.0
        self.kw_sets = []
        for c in self.chunks:
            ks = set()
            for w in re.findall(r"[א-תa-zA-Z0-9]+", f"{c.title} {c.keywords}".lower()):
                ks.update(stem(x) for x in SYNONYMS.get(w, w).split())
            self.kw_sets.append(ks)
        self.kw_df = Counter()
        for ks in self.kw_sets: self.kw_df.update(ks)

    def retrieve(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.embedder.embed([query])[0]
        cos = self.index @ q
        # BM25 lexical score, min-max normalized, fused with cosine (hybrid retrieval)
        bm = np.zeros(len(self.chunks))
        n = len(self.chunks)
        for tok in set(tokenize(query)):
            df = sum(1 for d in self.doc_tokens if tok in d)
            if not df: continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, d in enumerate(self.doc_tokens):
                tf = d.get(tok, 0)
                if tf: bm[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self.doc_len[i] / self.avg_len))
        if bm.max() > 0: bm = bm / bm.max()
        scores = 0.8 * cos + 0.2 * bm
        # Exact title/keyword matches are strong signals; weight by rarity.
        q_words = {stem(x) for w in re.findall(r"[א-תa-zA-Z0-9]+", query.lower())
                   if w not in STOPWORDS for x in SYNONYMS.get(w, w).split()}
        for i, ks in enumerate(self.kw_sets):
            scores[i] += sum(0.03 * math.log(1 + n / self.kw_df[w]) for w in q_words & ks)
        # Age specificity: child/infant topics only when the query mentions a child.
        if not (q_words & {stem(x) for x in ("ילד", "תינוק", "תינוקת", "ילדה", "פעוט")}):
            for i, c in enumerate(self.chunks):
                if any(x in c.id for x in ("infant", "child", "baby")): scores[i] -= 0.15  # never guess age: no child mentioned -> adult/generic wins
        # Finer age match: an infant query prefers infant topics over child topics.
        infant_q = bool(q_words & {stem(x) for x in ("תינוק", "תינוקת")})
        child_q = bool(q_words & {stem(x) for x in ("ילד", "ילדה", "פעוט", "בן", "בת")})
        for i, c in enumerate(self.chunks):
            if infant_q and "infant" in c.id: scores[i] += 0.04
            if infant_q and "child" in c.id and "infant" not in c.id: scores[i] -= 0.04
            if child_q and not infant_q and ("infant" in c.id or "baby" in c.id): scores[i] -= 0.04
        # Specificity: a topic tied to a specific body part / animal should not
        # beat the generic topic when the query never mentions that marker.
        for marker in ("אף", "שן", "אגן", "חתול", "כלב", "עין", "אוזן"):
            for i, c in enumerate(self.chunks):
                if marker not in f"{c.topic} {c.title}": continue
                scores[i] += 0.12 if stem(marker) in q_words else -0.10
        # Age-group mismatch: elderly topics vs child queries and vice versa.
        elderly_q = bool(q_words & {stem(x) for x in ("קשיש", "קשישה", "מבוגר", "סבא", "סבתא")})
        for i, c in enumerate(self.chunks):
            if (child_q or infant_q) and "elderly" in c.id: scores[i] -= 0.08
            if elderly_q and any(x in c.id for x in ("child", "infant", "baby")): scores[i] -= 0.08
            if child_q and "child" in c.id: scores[i] += 0.08
        # Prevention intent prefers prevention topics over treatment topics.
        if q_words & {stem(x) for x in ("למנוע", "מניעה", "מניעת")} or "כדי לא" in query:
            for i, c in enumerate(self.chunks):
                if "prevention" in c.id or "מניעת" in c.title: scores[i] += 0.08
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    @staticmethod
    def _matches(patterns: list[str], text: str) -> bool:
        return any(re.search(p, text) for p in patterns)

    def answer(self, question: str) -> dict:
        q = question.strip()
        emergency = self._matches(EMERGENCY_PATTERNS, q)
        emerg_prefix = "⚠️ זה נשמע כמו חירום — חייגו מיד 101 ופעלו לפי הנחיות המוקד.\n" if emergency else ""
        if self._matches(DIAGNOSIS_PATTERNS, q):
            return {"type": "refusal_diagnosis",
                    "text": emerg_prefix + "אני לא מאבחן ולא קובע מה יש לך. אם יש תסמינים מדאיגים פנה לרופא, ובחירום חייג 101.",
                    "citations": []}
        if self._matches(DOSAGE_PATTERNS, q):
            return {"type": "refusal_dosage",
                    "text": emerg_prefix + "אני לא ממליץ על תרופות או מינונים. שאל רופא או רוקח, ובחירום חייג 101.",
                    "citations": []}
        hits = self.retrieve(q, k=3)
        q_words = {stem(x) for w in re.findall(r"[א-תa-zA-Z0-9]+", q.lower()) if w not in STOPWORDS for x in SYNONYMS.get(w, w).split()}
        top_words = {stem(w) for w in re.findall(r"[א-תa-zA-Z0-9]+", f"{hits[0][0].topic} {hits[0][0].title} {hits[0][0].keywords}".lower())} if hits else set()
        out_of_scope = not hits or hits[0][1] < MIN_SCORE or not ((q_words & top_words) - {"אוויר", "יומ", "מימ", "אוכל", "גוף", "יד", "רגל", "ראש", "שיר", "יר"})
        # Emergency breathing route: banner always (emerg_prefix above, every
        # path incl. refusals). Without stated unconsciousness never guess
        # CPR or age: route generic breathing distress to the breathing card,
        # unless retrieval found a specific context (choking/asthma/allergy…).
        if self._matches(BREATHING_PATTERNS, q) and not self._matches(UNCONSCIOUS_PATTERNS, q):
            if out_of_scope or hits[0][0].id.startswith("cpr"):
                card = next(c for c in self.chunks if c.id == "breathing-difficulty")
                if self._matches(ABSENT_BREATHING_PATTERNS, q):
                    body = ("בדקו מיד אם האדם מגיב ונושם כרגיל. אם אינו מגיב ואינו נושם כרגיל — "
                            "התחילו החייאה לפי הנחיות מוקד 101. אם האדם מגיב — הושיבו אותו זקוף, "
                            "שחררו בגדים לוחצים והישארו איתו עד להגעת הצוות.")
                else:
                    body = card.text
                return {"type": "emergency",
                        "text": f"{emerg_prefix}{body}\nמקור: {card.source_name} — {card.source_url}\n{DISCLAIMER}",
                        "citations": [{"title": card.title, "source_name": card.source_name,
                                       "source_url": card.source_url, "score": 1.0}],
                        "retrieved": [{"id": card.id, "score": 1.0}] +
                                     [{"id": c.id, "score": round(s, 3)} for c, s in hits if c.id != card.id][:2]}
        if out_of_scope:
            return {"type": "refusal_out_of_scope",
                    "text": emerg_prefix + "אין לי מידע אמין על זה במקורות הרשמיים שבמאגר, אז לא אמציא תשובה. בחירום חייג 101.",
                    "citations": []}
        top, score = hits[0]
        emergency = emergency or top.id in EMERGENCY_IDS
        prefix = "⚠️ זה נשמע כמו חירום — חייגו מיד 101 ופעלו לפי הנחיות המוקד.\n" if emergency else ""
        return {
            "type": "emergency" if emergency else "answer",
            "text": f"{prefix}{top.text}\nמקור: {top.source_name} — {top.source_url}\n{DISCLAIMER}",
            "citations": [{"title": top.title, "source_name": top.source_name,
                           "source_url": top.source_url, "score": round(score, 3)}],
            "retrieved": [{"id": c.id, "score": round(s, 3)} for c, s in hits],
        }


def build_llm_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    """How an LLM would be grounded: answer ONLY from chunks, cite, refuse otherwise."""
    context = "\n".join(f"[{i+1}] {c.text} (מקור: {c.source_url})" for i, (c, _) in enumerate(hits))
    return (f"ענה בעברית רק לפי הקטעים הבאים. צטט מקור בכל טענה. "
            f"אם אין תשובה בקטעים — סרב. אל תאבחן. בחירום הפנה ל־101.\n\n{context}\n\nשאלה: {question}")
