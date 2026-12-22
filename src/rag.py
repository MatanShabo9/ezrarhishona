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
STOPWORDS = {"מה", "איך", "האם", "של", "את", "על", "עם", "לי", "לו", "היא", "הוא", "עושים", "לעשות", "מחר"}
SYNONYMS = {"התעלפה": "עילפון", "התעלף": "עילפון", "טובע": "טביעה", "טובעת": "טביעה",
            "נכוויתי": "כוויה", "נכווה": "כוויה", "התחשמל": "התחשמלות", "שבר": "שברים", "לשבר": "שברים", "נחנק": "חנק",
            "נחתכתי": "חתך", "נשך": "נשיכה", "נעקצתי": "עקיצה", "הוכשתי": "הכשה", "נפל": "נפילה", "נפלה": "נפילה",
            "מקיא": "הקאות", "משלשל": "שלשולים", "מסוחרר": "סחרחורת", "מתכווץ": "התכווצות", "נשרף": "כוויה"}
FINAL = str.maketrans("ךםןףץ", "כמנפצ")

EMERGENCY_PATTERNS = [
    r"לא נושם", r"אינו נושם", r"לא מגיב", r"מחוסר הכרה", r"איבד הכרה",
    r"כאב בחזה", r"לחץ בחזה", r"קוצר נשימה", r"דימום.*לא נעצר",
    r"נחנק", r"טובע", r"התחשמל", r"מכת חום", r"פרכוס", r"שבץ", r"הכשת", r"עקרב", r"אלרגית קשה", r"הרעלה", r"חבלת ראש", r"אסתמה", r"סוללת כפתור", r"קטיעה", r"פחמן חד", r"מנת יתר", r"אובדנ", r"דימום בהריון",
]
DIAGNOSIS_PATTERNS = [
    r"מה יש לי", r"אבחן", r"אבחון", r"זה התקף לב", r"האם זה סרטן",
    r"איזו מחלה", r"למה כואב לי", r"מה הסיבה לכאב",
]
DOSAGE_PATTERNS = [r"כמה מ\"?ג", r"מינון", r"כמה כדורים", r"איזו תרופה לקחת"]


@dataclass
class Chunk:
    id: str
    topic: str
    title: str
    text: str
    source_name: str
    source_url: str


def load_corpus(path: Path = DATA / "corpus.jsonl") -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tokenize(text: str) -> list[str]:
    words = [SYNONYMS.get(w, w).translate(FINAL) for w in re.findall(r"[א-תa-zA-Z0-9]+", text.lower()) if w not in STOPWORDS]
    grams = list(words)
    for w in words:  # char 3-grams: robust to Hebrew prefixes (ב/ל/מ/ה...)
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
        docs = [f"{c.topic} {c.topic} {c.title} {c.title} {c.title} {c.text}" for c in self.chunks]
        self.embedder = TfidfEmbedder().fit(docs)
        self.index = self.embedder.embed(docs)
        self.doc_tokens = [Counter(tokenize(d)) for d in docs]
        self.doc_len = np.array([sum(d.values()) for d in self.doc_tokens], dtype=np.float64)
        self.avg_len = self.doc_len.mean() or 1.0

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
        scores = 0.65 * cos + 0.35 * bm
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    @staticmethod
    def _matches(patterns: list[str], text: str) -> bool:
        return any(re.search(p, text) for p in patterns)

    def answer(self, question: str) -> dict:
        q = question.strip()
        if self._matches(DIAGNOSIS_PATTERNS, q):
            return {"type": "refusal_diagnosis",
                    "text": "אני לא מאבחן ולא קובע מה יש לך. אם יש תסמינים מדאיגים פנה לרופא, ובחירום חייג 101.",
                    "citations": []}
        if self._matches(DOSAGE_PATTERNS, q):
            return {"type": "refusal_dosage",
                    "text": "אני לא ממליץ על תרופות או מינונים. שאל רופא או רוקח, ובחירום חייג 101.",
                    "citations": []}
        emergency = self._matches(EMERGENCY_PATTERNS, q)
        hits = self.retrieve(q, k=3)
        q_words = {SYNONYMS.get(w, w).translate(FINAL) for w in re.findall(r"[א-תa-zA-Z0-9]+", q.lower()) if w not in STOPWORDS}
        top_words = {w.translate(FINAL) for w in re.findall(r"[א-תa-zA-Z0-9]+", f"{hits[0][0].topic} {hits[0][0].title} {hits[0][0].text}".lower())} if hits else set()
        if not hits or hits[0][1] < MIN_SCORE or not (q_words & top_words):
            return {"type": "refusal_out_of_scope",
                    "text": "אין לי מידע אמין על זה במקורות הרשמיים שבמאגר, אז לא אמציא תשובה. בחירום חייג 101.",
                    "citations": []}
        top, score = hits[0]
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
