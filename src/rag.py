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

# --- Structural distress detection (separate from retrieval) -----------------
# Rule: distress words -> 101 banner ALWAYS, whatever retrieval finds.
# A specific card is shown only when the question states the context it
# needs (age group, responsiveness, cause). Otherwise: banner + generic
# guidance only. Detection is token/concept based with negation handling,
# not a list of exact phrases, so close paraphrases do not break it:
#   "היא לא יכולה לקחת אוויר"  -> distress (negated ability + air intake)
#   "היא מצליחה להכניס אוויר"  -> no distress (positive ability, no negation)
#   "אני לא מצליח בכלל לנשום"  -> distress (modifier inside the phrase)
_NEG = {"לא", "אינו", "אינה", "איני", "איננו", "אין", "בלי", "ללא"}
_ABILITY = {"מצליח", "מצליחה", "מצליחים", "מצליחות", "יכול", "יכולה", "יכולים",
            "יכולות", "מסוגל", "מסוגלת", "מסוגלים"}
_BREATH_VERB = {"לנשום", "נושם", "נושמת", "נושמים", "נושמות"}
_BREATH_NOUN = {"נשימה", "נשימת", "נשימות"}
_AIR = {"אוויר", "אויר"}
_INTAKE = {"להכניס", "לקחת", "לשאוף", "מכניס", "מכניסה"}
_DIFFICULTY = {"מתקשה", "מתקשים", "מתקשות", "קשה", "בקושי"}
_CHOKING = {"נחנק", "נחנקת", "נחנקים", "חנק", "משתנק", "משתנקת"}
_INFANT = {"תינוק", "תינוקת", "תינוקות"}
_CHILD = {"ילד", "ילדה", "פעוט", "פעוטה", "ילדים", "קטין"}
_ADULT = {"מבוגר", "מבוגרת", "אדם", "איש", "אישה", "גבר", "בעלי", "אשתי",
          "אבא", "אמא", "סבא", "סבתא", "קשיש", "קשישה", "בחור", "בחורה"}
_PREGNANT = {"הריון", "בהריון", "היריון", "בהיריון", "הרה"}
_FUNCTION = _NEG | _ABILITY | _BREATH_VERB | _BREATH_NOUN | _AIR | _INTAKE | _DIFFICULTY | _CHOKING


def _tokens(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[א-תa-zA-Z0-9]+", text):
        if len(t) > 2 and t[0] in "וש" and t[1:] in _FUNCTION:
            t = t[1:]  # ולא -> לא, שאין -> אין
        out.append(t)
    return out


def _near(a: list[int], b: list[int], dist: int) -> bool:
    return any(abs(i - j) <= dist for i in a for j in b)


_NUM_WORDS = {"אחד": 1, "אחת": 1, "שניים": 2, "שתיים": 2, "שלושה": 3, "שלוש": 3,
              "ארבעה": 4, "ארבע": 4, "חמישה": 5, "חמש": 5, "שישה": 6, "שש": 6,
              "שבעה": 7, "שבע": 7, "שמונה": 8, "תשעה": 9, "תשע": 9, "עשרה": 10,
              "עשר": 10, "עשרים": 20, "שלושים": 30, "ארבעים": 40, "חמישים": 50,
              "שישים": 60, "שבעים": 70, "שמונים": 80, "תשעים": 90, "מאה": 100}


def _narrator_age(text: str, start: int, toks: list[str]) -> bool:
    """True when an age expression is the narrator's own ("אני בן 8") while
    the distress is about someone else ("אישה לא נושמת אבל אני בן 8"):
    the narrator's age must never be applied to the patient. With no other
    patient stated ("אני בן 70 ולא מצליח לנשום") the age is the patient's."""
    if not re.search(r"אני\s+(עצמי\s+)?$", text[:start]):
        return False
    age_toks = set(toks) | {t[1:] for t in toks if len(t) > 2 and t[0] in "הלבמ"}
    return bool(age_toks & (_INFANT | _CHILD | _ADULT) or {"היא", "הוא"} & set(toks))


def _parse_age(text: str, toks: list[str]) -> str | None:
    """Age group from a stated age: unit AND value decide, never the mere
    presence of a digit. "בן 70" is an adult (years implied), "בת 8 חודשים"
    is an infant, "בן שלושה שבועות" is an infant, "בן 8" is a child.
    Explicit age words are the fallback; on doubt return None (generic)."""
    # Numeric age: בן/בת/גיל <number> [חודשים|שנים|שבועות|ימים]; no unit = years.
    m = re.search(r"(?:בן|בת|גיל)\s+(\d+(?:\.\d+)?)\s*(חודשים|חודש|שנים|שנה|שבועות|שבוע|ימים|יום)?", text)
    if m and _narrator_age(text, m.start(), toks):
        m = None  # narrator's age; fall through to patient age words / None
    if m:
        value, unit = float(m.group(1)), m.group(2)
        if unit in {"חודשים", "חודש"}:
            return "infant" if value < 12 else "child"
        if unit in {"שבועות", "שבוע", "ימים", "יום"}:
            return "infant"
        return "infant" if value < 1 else "child" if value < 18 else "adult"
    # Hebrew number words: בת שמונה חודשים / בן חמש (שנים) / בן שבעים.
    m = re.search(r"(?:בן|בת|גיל)\s+(" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True))
                  + r")\s*(חודשים|חודש|שנים|שנה|שבועות|שבוע|ימים|יום)?", text)
    if m and _narrator_age(text, m.start(), toks):
        m = None
    if m:
        value, unit = _NUM_WORDS[m.group(1)], m.group(2)
        if unit in {"חודשים", "חודש"}:
            return "infant" if value < 12 else "child"
        if unit in {"שבועות", "שבוע", "ימים", "יום"}:
            return "infant"
        return "child" if value < 18 else "adult"
    if re.search(r"(בן|בת) חצי שנה", text):
        return "infant"
    if re.search(r"(בן|בת) (חודש|חודשיים|שבוע|שבועיים)", text):
        return "infant"
    if re.search(r"(בן|בת) (שנה|שנתיים)", text):
        return "child"
    # Age words may carry a one-letter prefix: התינוק, לילדה, לתינוקת.
    age_toks = set(toks) | {t[1:] for t in toks if len(t) > 2 and t[0] in "הלבמ"}
    if age_toks & _INFANT:
        return "infant"
    if age_toks & _CHILD:
        return "child"
    if age_toks & _ADULT:
        return "adult"
    return None


def _clause_breathing(text: str) -> tuple[bool, bool, bool]:
    """(absent, unable, difficulty) for one clause. A normal-breathing
    statement suppresses difficulty only inside its own clause, so
    "יש לי קוצר נשימה אבל היא נושמת כרגיל" keeps the banner."""
    toks = _tokens(text)
    idx = lambda words: [i for i, t in enumerate(toks) if t in words]
    neg, ability = idx(_NEG), idx(_ABILITY)
    bverb, bnoun, air, intake = idx(_BREATH_VERB), idx(_BREATH_NOUN), idx(_AIR), idx(_INTAKE)
    breath = bverb + bnoun
    normal = bool(re.search(r"(אין|בלי|ללא) (לי |לו |לה )?קושי", text)
                  or re.search(r"לא קשה (לי |לו |לה )?לנשום", text)
                  or re.search(r"(?<!לא )(נושם|נושמת|נושמים) (כרגיל|רגיל|בסדר)", text))
    absent = False
    for i in bverb:
        if toks[i] != "לנשום" and any(0 < i - j <= 3 for j in neg):
            if not (i + 1 < len(toks) and toks[i + 1] in {"עמוק", "טוב", "חופשי"}):
                absent = True
    absent = absent or bool(
        _near(idx({"הפסיק", "הפסיקה", "הפסיקו", "עצר", "עצרה"}), idx({"לנשום"}), 3)
        or _near(idx({"אין", "בלי", "ללא"}), bnoun, 2)
        or _near(bnoun, idx({"נעצרה", "נפסקה", "עצרה", "הפסיקה"}), 2))
    neg_ability = [i for i in ability if any(0 < i - j <= 3 for j in neg)]
    unable = _near(neg_ability, breath, 5) or (
        _near(neg_ability, intake, 4) and _near(intake, air, 3))
    difficulty = (
        _near(idx(_DIFFICULTY), breath, 5)
        or (_near(idx(_DIFFICULTY), intake, 4) and _near(intake, air, 3))
        or _near(idx({"קושי", "קוצר"}), bnoun, 3)
        or _near(bnoun, idx({"קשה", "כבדה", "מאומצת", "שטחית", "מהירה"}), 2)
        or _near(idx({"אין", "חסר", "חסרה", "נגמר", "נגמרה"}), air, 3)
        or _near(idx({"לא"}), idx({"נכנס", "נכנסת"}), 2) and _near(idx({"נכנס", "נכנסת"}), air, 3)
        or bool(idx(_CHOKING)))
    if normal and not absent:
        difficulty = False
    return absent, bool(unable), bool(difficulty)


def _negated_before(toks: list[str], words: set[str]) -> bool:
    """True when every occurrence of `words` is negated just before it:
    "אין לו אסתמה" / "בלי משאף" do not state the cause."""
    hits = [i for i, t in enumerate(toks) if t in words]
    if not hits:
        return False
    neg = [i for i, t in enumerate(toks) if t in _NEG]
    return all(any(0 < i - j <= 3 for j in neg) for i in hits)


# Cause words -> the cards they would select. A negated cause ("אין לי
# אלרגיה", "אין לי חרדה") must never display that cause's card, in the
# specific-context route or via plain retrieval.
CAUSE_CARDS = [
    ({"אלרגיה", "אלרגי", "אלרגית", "אנפילקסיס", "אפיפן"}, {"allergy-1", "epipen-1"}),
    ({"חרדה", "פאניקה"}, {"anxiety-1"}),
    ({"אסתמה", "משאף", "ספייסר"}, {"asthma-1", "asthma-spacer"}),
]


def _stated(toks: list[str], words: set[str]) -> bool:
    """Cause mentioned and not (only) negated: "אין לו אסתמה" states nothing."""
    return bool(set(toks) & words) and not _negated_before(toks, words)


def negated_card_ids(text: str) -> set[str]:
    toks = _tokens(text)
    out: set[str] = set()
    for words, ids in CAUSE_CARDS:
        if set(toks) & words and _negated_before(toks, words):
            out |= ids
    return out


def detect_distress(text: str) -> dict:
    """Emergency/distress state from the words alone, before any retrieval."""
    toks = _tokens(text)
    idx = lambda words: [i for i, t in enumerate(toks) if t in words]
    neg, ability = idx(_NEG), idx(_ABILITY)
    # Breathing distress is judged clause by clause (אבל / punctuation):
    # a normal statement about someone else never cancels stated distress.
    clauses = [c for c in re.split(r"(?:^|\s)(?:אבל|אך)(?=\s|$)|[.;!?،,]", text) if c.strip()]
    parts = [_clause_breathing(c) for c in clauses] or [(False, False, False)]
    absent = any(p[0] for p in parts)
    breathing = any(any(p) for p in parts)
    normal = bool(re.search(r"(אין|בלי|ללא) (לי |לו |לה )?קושי", text)
                  or re.search(r"לא קשה (לי |לו |לה )?לנשום", text)
                  or re.search(r"(?<!לא )(נושם|נושמת|נושמים) (כרגיל|רגיל|בסדר)", text))
    neg_ability = [i for i in ability if any(0 < i - j <= 3 for j in neg)]
    bverb, bnoun, air, intake = idx(_BREATH_VERB), idx(_BREATH_NOUN), idx(_AIR), idx(_INTAKE)
    positive = bool(ability and not neg_ability and not breathing
                    and (_near(ability, bverb + bnoun, 5)
                         or (_near(ability, intake, 4) and _near(intake, air, 3))))
    unconscious = bool(
        any(toks[i] in {"מגיב", "מגיבה", "מגיבים"} and any(0 < i - j <= 3 for j in neg)
            for i in range(len(toks)))
        or re.search(r"מחוסר(ת)? הכרה|איבד(ה)? (את )?ההכרה|התמוטט(ה)?", text)
        or _near(idx({"אין", "בלי", "ללא"}), idx({"דופק"}), 2))
    age = _parse_age(text, toks)
    # A negated cause is not a stated cause: "אין לו אסתמה" is no emergency.
    other = any(re.search(p, text) for p in OTHER_EMERGENCY_PATTERNS)
    if "אסתמה" in toks and not _negated_before(toks, {"אסתמה"}):
        other = True
    return {"emergency": bool(breathing or unconscious or other),
            "breathing": breathing, "absent": absent, "unconscious": unconscious,
            "age": age, "pregnant": bool(idx(_PREGNANT)),
            "normal_breathing": bool(normal or positive) and not breathing}


OTHER_EMERGENCY_PATTERNS = [
    r"טובעת", r"התחשמלה", r"כאב בחזה", r"לחץ בחזה", r"דימום.*לא נעצר",
    r"טובע", r"שוקע", r"קטיעה|נקטע", r"להתאבד|רוצה למות", r"התחשמל", r"מכת חום", r"פרכוס", r"שבץ", r"הכשת", r"עקרב", r"אלרגית קשה", r"הכיש", r"תתאבד", r"שפתיים.*נפח|נפיחות.*אלרגיה", r"הרעלה", r"חבלת ראש", r"סוללת כפתור", r"פחמן חד", r"מנת יתר", r"אובדנ", r"דימום בהריון",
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

    def _card_answer(self, card: Chunk, prefix: str, body: str | None = None,
                     hits: list | None = None) -> dict:
        return {"type": "emergency" if prefix else "answer",
                "text": f"{prefix}{body or card.text}\nמקור: {card.source_name} — {card.source_url}\n{DISCLAIMER}",
                "citations": [{"title": card.title, "source_name": card.source_name,
                               "source_url": card.source_url, "score": 1.0}],
                "retrieved": [{"id": card.id, "score": 1.0}] +
                             [{"id": c.id, "score": round(sc, 3)} for c, sc in (hits or [])
                              if c.id != card.id][:2]}

    def _specific_context(self, q: str, d: dict) -> str | None:
        """A specific card only when the question states its context (cause/age).
        Returns a corpus id, "generic" for stated-but-age-unknown choking, or None."""
        tok_list = _tokens(q)
        toks = set(tok_list)
        if _stated(tok_list, {"אלרגיה", "אלרגי", "אלרגית", "אנפילקסיס", "אפיפן"}) or (
                toks & {"בוטנים", "אגוזים", "בוטן"} and re.search(r"נפח|נפיחות|שפתיים", q)
                and not _negated_before(tok_list, {"בוטנים", "אגוזים", "בוטן"})):
            return "allergy-1"
        # A negated cause is not a stated cause ("אין לו אסתמה").
        if "ספייסר" in q and not _negated_before(tok_list, {"ספייסר"}):
            return "asthma-spacer"
        asthma_words = {"אסתמה", "משאף", "צפצופים", "צפצוף"}
        if toks & asthma_words and not _negated_before(tok_list, asthma_words):
            return "asthma-1"
        if re.search(r"(חור|נדקר|פצע|דקירה).{0,12}בחזה|בחזה.{0,12}(חור|פצע)", q) \
                and not _negated_before(tok_list, {"חור", "פצע", "דקירה"}):
            return "chest-wound"
        if _stated(tok_list, {"עשן", "שרפה", "שריפה", "בוער", "בוערת"}):
            return "smoke-1"
        if _stated(tok_list, {"טובע", "טובעת", "טביעה", "שוקע", "שוקעת"}):
            return "drowning-1"
        if _stated(tok_list, {"חרדה", "פאניקה"}) and not d["absent"] and not d["unconscious"]:
            return "anxiety-1"
        if ("מכת חום" in q and not _negated_before(tok_list, {"מכת"})) or (
                re.search(r"התמוטט", q) and "חום" in toks):
            return "heat-1"
        if re.search(r"(פותחים|פתיחת).{0,16}(נתיב|דרכי) (ה)?נשימה|נתיב אוויר", q):
            return "airway-1"
        if re.search(r"נשימה מהירה|היפרוונטילציה", q) and toks & {"לחץ", "חרדה", "סחרחורת", "מלחץ"}:
            return "hyperventilation"
        weak_cough = bool(re.search(r"משתעל(ת)? חלש|שיעול חלש", q))
        choking = bool(_stated(tok_list, _CHOKING | {"בלע", "בלעה", "בלעתי"})
                       or "גוף זר" in q or (weak_cough and d["age"] in {"infant", "child"}))
        if choking:
            if d["pregnant"]:
                return "choking-pregnant"
            return {"infant": "choking-infant", "child": "choking-child",
                    "adult": "choking-adult"}.get(d["age"], "generic")
        return None

    def answer(self, question: str) -> dict:
        q = question.strip()
        # 1) Distress detection first, independent of retrieval: the 101
        #    banner follows the words, on every path (answer/refusal/no-hit).
        d = detect_distress(q)
        emerg_prefix = "⚠️ זה נשמע כמו חירום — חייגו מיד 101 ופעלו לפי הנחיות המוקד.\n" if d["emergency"] else ""
        if self._matches(DIAGNOSIS_PATTERNS, q):
            return {"type": "refusal_diagnosis",
                    "text": emerg_prefix + "אני לא מאבחן ולא קובע מה יש לך. אם יש תסמינים מדאיגים פנה לרופא, ובחירום חייג 101.",
                    "citations": []}
        if self._matches(DOSAGE_PATTERNS, q):
            return {"type": "refusal_dosage",
                    "text": emerg_prefix + "אני לא ממליץ על תרופות או מינונים. שאל רופא או רוקח, ובחירום חייג 101.",
                    "citations": []}
        if d["normal_breathing"] and not d["emergency"]:
            return {"type": "no_distress",
                    "text": "לא זוהתה מצוקה נשימתית מהניסוח. אם מופיע קושי בנשימה, כאב בחזה או החמרה — חייגו 101.",
                    "citations": [], "retrieved": []}
        exact = next((c for c in self.chunks if c.title == q), None)
        if exact is not None:
            prefix = emerg_prefix or ("⚠️ זה נשמע כמו חירום — חייגו מיד 101 ופעלו לפי הנחיות המוקד.\n"
                                      if exact.id in EMERGENCY_IDS else "")
            return self._card_answer(exact, prefix)
        hits = self.retrieve(q, k=3)
        # 2) Breathing/unresponsive distress: specific card only with stated
        #    context; otherwise banner + generic guidance. Retrieval never
        #    guesses age, responsiveness, or an unrelated topic here.
        if d["breathing"] or d["unconscious"]:
            generic = next(c for c in self.chunks if c.id == "breathing-difficulty")
            # Not breathing + unresponsive outranks every cause card:
            # "תינוקת לא נושמת ולא מגיבה אבל יש לה אסתמה" is infant CPR,
            # not an asthma-attack card.
            specific = None if (d["unconscious"] and d["absent"]) else self._specific_context(q, d)
            if specific and specific != "generic":
                card = next(c for c in self.chunks if c.id == specific)
                return self._card_answer(card, emerg_prefix, hits=hits)
            if d["unconscious"] and d["absent"]:
                cpr = {"infant": "cpr-infant", "child": "cpr-child",
                       "adult": "cpr-1"}.get(d["age"])
                if cpr:
                    card = next(c for c in self.chunks if c.id == cpr)
                    return self._card_answer(card, emerg_prefix, hits=hits)
                body = ("האדם אינו מגיב ואינו נושם כרגיל, אך הגיל לא צוין — אין לנחש. "
                        "חייגו 101 מיד, ציינו למוקד את הגיל המשוער, והתחילו החייאה "
                        "בדיוק לפי הנחיות המוקד עד להגעת הצוות.")
                return self._card_answer(generic, emerg_prefix, body=body, hits=hits)
            if specific == "generic":  # choking stated, age not stated
                body = ("עודדו שיעול אם האדם משתעל ביעילות. אם אינו יכול לנשום, לדבר או "
                        "לשעול — חייגו 101 מיד ופעלו לפי הנחיות המוקד; ההנחיה תלויה "
                        "בגיל, שלא צוין, ולכן אין לנחש כאן.")
                return self._card_answer(generic, emerg_prefix, body=body, hits=hits)
            if d["absent"] or d["unconscious"]:
                body = ("בדקו מיד אם האדם מגיב ונושם כרגיל. אם אינו מגיב ואינו נושם כרגיל — "
                        "התחילו החייאה לפי הנחיות מוקד 101. אם האדם מגיב — הושיבו אותו זקוף, "
                        "שחררו בגדים לוחצים והישארו איתו עד להגעת הצוות.")
                return self._card_answer(generic, emerg_prefix, body=body, hits=hits)
            return self._card_answer(generic, emerg_prefix, hits=hits)
        # A negated condition is not a topic: "אין לי חרדה" must not retrieve
        # the anxiety card. Drop negated-cause cards; if nothing else in the
        # question matches, say no condition was stated instead of guessing.
        neg_ids = negated_card_ids(q)
        if neg_ids:
            kept = [(c, sc) for c, sc in hits if c.id not in neg_ids]
            if len(kept) != len(hits):
                hits = kept
                # The next hit may be an age-specific CPR/choking card that
                # only surfaced because the negated card was removed; with
                # no distress and no explicit CPR/choking request, that is
                # not an emergency — do not manufacture one.
                if hits and hits[0][0].id.startswith(("cpr", "choking")) \
                        and not d["emergency"] \
                        and not re.search(r"החייאה|חנק|נחנק|משתנק", q):
                    hits = []
                if not hits:
                    return {"type": "no_condition",
                            "text": emerg_prefix + "מהניסוח לא צוין מצב שדורש הנחיה. אם מופיעים תסמינים או מצוקה — בחירום חייגו 101.",
                            "citations": [], "retrieved": []}
        q_words = {stem(x) for w in re.findall(r"[א-תa-zA-Z0-9]+", q.lower()) if w not in STOPWORDS for x in SYNONYMS.get(w, w).split()}
        top_words = {stem(w) for w in re.findall(r"[א-תa-zA-Z0-9]+", f"{hits[0][0].topic} {hits[0][0].title} {hits[0][0].keywords}".lower())} if hits else set()
        out_of_scope = not hits or hits[0][1] < MIN_SCORE or not ((q_words & top_words) - {"אוויר", "יומ", "מימ", "אוכל", "גוף", "יד", "רגל", "ראש", "שיר", "יר"})
        if out_of_scope and neg_ids:
            return {"type": "no_condition",
                    "text": emerg_prefix + "מהניסוח לא צוין מצב שדורש הנחיה. אם מופיעים תסמינים או מצוקה — בחירום חייגו 101.",
                    "citations": [], "retrieved": []}
        if out_of_scope:
            return {"type": "refusal_out_of_scope",
                    "text": emerg_prefix + "אין לי מידע אמין על זה במקורות הרשמיים שבמאגר, אז לא אמציא תשובה. בחירום חייג 101.",
                    "citations": []}
        top, score = hits[0]
        # Age/responsiveness-specific cards need stated context even outside
        # the distress route; an exact topic-title click is explicit context.
        exact_title = q == top.title
        if top.id.startswith(("cpr", "choking")) and not exact_title:
            allowed = (top.id == "cpr-infant" and d["age"] == "infant"
                       or top.id == "cpr-child" and d["age"] in {"child", "infant"}
                       or top.id == "cpr-1" and d["age"] == "adult"
                       or top.id == "choking-infant" and d["age"] == "infant"
                       or top.id == "choking-child" and d["age"] == "child"
                       or top.id == "choking-adult" and d["age"] == "adult"
                       or top.id == "choking-pregnant" and d["pregnant"])
            if not allowed:
                generic = next(c for c in self.chunks if c.id == "breathing-difficulty")
                body = ("ההנחיה הספציפית תלויה בגיל ובמצב התגובה, שלא צוינו — אין לנחש. "
                        "בחירום חייגו 101 וציינו למוקד את הגיל ומצב התגובה.")
                return self._card_answer(generic, emerg_prefix or
                                         "⚠️ זה נשמע כמו חירום — חייגו מיד 101 ופעלו לפי הנחיות המוקד.\n",
                                         body=body, hits=hits)
        emergency = d["emergency"] or (exact_title and top.id in EMERGENCY_IDS)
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
