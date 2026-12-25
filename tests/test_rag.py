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

def test_fever_child_aligns_young_infant_guidance_and_retains_older_child_warnings():
    a = rag.answer("חום גבוה בילד")
    assert a["retrieved"][0]["id"] == "fever-child"
    assert "38°C ומעלה" in a["text"] and "מעל 38" not in a["text"]
    assert "לפני גיל חודשיים: פנו מיד לחדר מיון, גם אם אין תסמינים נוספים." in a["text"]
    assert "מגיל חודשיים ועד גיל שלושה חודשים עם חום של 38°C ומעלה: פנו לבדיקה רפואית דחופה." in a["text"]
    assert "אם התינוק רפוי, ישנוני באופן חריג או פחות ערני, פנו מיד לחדר מיון." in a["text"]
    assert "בתינוקות מגיל שלושה חודשים ובילדים" in a["text"]
    assert "קשיי נשימה, אפטיות, ישנוניות חריגה, סירוב לשתות או החמרה" in a["text"]
    assert a["citations"][0]["source_url"].endswith("/viral-diseases/meningitis/")


def test_infant_cpr_calls_101_and_starts_cpr_under_dispatch():
    a = rag.answer("תינוק לא נושם ולא מגיב")
    assert a["type"] == "emergency"
    assert a["retrieved"][0]["id"] == "cpr-infant"
    assert "אם התינוק לא מגיב ולא נושם כרגיל, חייגו מיד 101." in a["text"]
    assert "התחילו מיד בהחייאת תינוק ופעלו לפי הנחיות מוקד מד״א." in a["text"]
    assert "בשתי אצבעות" not in a["text"] and "תנוחת התאוששות" not in a["text"]
    assert a["citations"][0]["source_url"] == "https://www.mdais.org/101/howto-ambulance"


def test_young_infant_fever_at_exactly_38_covers_both_age_bands():
    for age in ("חודש", "חודשיים"):
        a = rag.answer(f"לתינוק בן {age} יש 38 חום")
        assert a["retrieved"][0]["id"] == "infant-fever-young"
        assert "38°C ומעלה" in a["text"]
        assert "לפני גיל חודשיים, פנו מיד לחדר מיון, גם אם אין תסמינים נוספים." in a["text"]
        assert "מגיל חודשיים ועד גיל שלושה חודשים, פנו לבדיקה רפואית דחופה." in a["text"]
        assert "אם התינוק רפוי, ישנוני באופן חריג או פחות ערני, פנו מיד לחדר מיון." in a["text"]
        assert a["citations"][0]["source_url"].endswith("/viral-diseases/meningitis/")
