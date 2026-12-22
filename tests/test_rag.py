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
