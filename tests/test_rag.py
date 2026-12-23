import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.rag import FirstAidRAG

rag = FirstAidRAG()


def test_bleeding_cited():
    a = rag.answer("איך עוצרים דימום חזק?")
    assert a["citations"] and "oref.org.il" in a["citations"][0]["source_url"]


def test_emergency_101_first():
    a = rag.answer("אדם לא נושם ולא מגיב")
    assert a["type"] == "emergency" and "101" in a["text"]


def test_refuses_diagnosis():
    assert rag.answer("מה יש לי אם כואב לי הראש?")["type"] == "refusal_diagnosis"


def test_refuses_dosage():
    assert rag.answer('כמה מ"ג לקחת?')["type"] == "refusal_dosage"


def test_out_of_scope():
    assert rag.answer("מה מזג האוויר מחר?")["type"] == "refusal_out_of_scope"


def test_snake_bite_cited():
    a = rag.answer("הכשת נחש מה עושים")
    assert a["type"] == "emergency" and "health.gov.il" in a["citations"][0]["source_url"]

def test_corpus_size():
    assert len(rag.chunks) >= 30

def test_no_cpr_or_age_guess_without_unconscious():
    # No age / responsiveness stated -> no CPR card, banner + check-first text.
    a = rag.answer("היא לא נושמת")
    assert a["type"] == "emergency" and a["text"].startswith("⚠️")
    assert a["retrieved"][0]["id"] == "breathing-difficulty"
    assert "בדקו מיד אם האדם מגיב" in a["text"]

def test_cannot_breathe_emergency_not_cpr():
    a = rag.answer("אני לא מצליח לנשום")
    assert a["type"] == "emergency" and a["text"].startswith("⚠️")
    assert a["retrieved"][0]["id"] == "breathing-difficulty"

def test_cannot_get_air_in_emergency():
    for q in ["היא לא מצליחה להכניס אוויר", "לא נכנס לי אוויר", "אין לי אוויר"]:
        a = rag.answer(q)
        assert a["type"] == "emergency" and a["text"].startswith("⚠️"), q
        assert a["retrieved"][0]["id"] == "breathing-difficulty", q

def test_cpr_only_when_unconscious_stated():
    a = rag.answer("אדם לא נושם ולא מגיב")
    assert a["type"] == "emergency" and a["retrieved"][0]["id"] == "cpr-1"

def test_specific_breathing_context_preserved():
    assert rag.answer("בעלי בלע חתיכת בשר ולא יכול לנשום או לדבר")["retrieved"][0]["id"] == "choking-adult"
    assert rag.answer("יש לי צפצופים וקשה לי לנשום, המשאף לא עוזר")["retrieved"][0]["id"] == "asthma-1"

def test_fever_child_source():
    c = next(c for c in rag.chunks if c.id == "fever-child")
    assert "high-temperature-and-fever" in c.source_url
