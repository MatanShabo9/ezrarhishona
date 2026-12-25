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

# --- Patient-bound distress detection (separate from retrieval) -------------
# Design: detected distress -> 101 banner, whatever retrieval finds. A
# specific card is shown only when age/responsiveness/cause are bound to
# the one distressed patient; on doubt, banner + generic guidance.
# Detection is a Hebrew heuristic (token/concept based, negation-aware),
# regression-tested on the phrasings in tests/test_emergency_variations.py;
# it is not a guarantee for every possible phrasing:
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
        if len(t) > 2 and t[0] in "ושב" and t[1:] in _FUNCTION:
            t = t[1:]  # ולא -> לא, שאין -> אין
        out.append(t)
    return out


def _near(a: list[int], b: list[int], dist: int) -> bool:
    return any(abs(i - j) <= dist for i in a for j in b)


_NUM_WORDS = {"אחד": 1, "אחת": 1, "שניים": 2, "שתיים": 2, "שני": 2, "שתי": 2,
              "שלושה": 3, "שלוש": 3, "ארבעה": 4, "ארבע": 4, "חמישה": 5, "חמש": 5,
              "שישה": 6, "שש": 6, "שבעה": 7, "שבע": 7, "שמונה": 8, "תשעה": 9,
              "תשע": 9, "עשרה": 10, "עשר": 10, "עשרים": 20, "שלושים": 30,
              "ארבעים": 40, "חמישים": 50, "שישים": 60, "שבעים": 70,
              "שמונים": 80, "תשעים": 90, "מאה": 100, "מאתיים": 200}
_TEEN_ONES = {"אחד": 1, "אחת": 1, "שנים": 2, "שתים": 2, "שלושה": 3, "שלוש": 3,
              "ארבעה": 4, "ארבע": 4, "חמישה": 5, "חמש": 5, "שישה": 6, "שש": 6,
              "שבעה": 7, "שבע": 7, "שמונה": 8, "תשעה": 9, "תשע": 9}
_UNITS = {"יום": "days", "ימים": "days", "יומיים": "days2",
          "שבוע": "weeks", "שבועות": "weeks", "שבועיים": "weeks2",
          "חודש": "months", "חודשים": "months", "חודשיים": "months2",
          "שנה": "years", "שנים": "years", "שנתיים": "years2"}


def _age_group(value: float, unit: str | None) -> str:
    if unit == "days":
        return "infant" if value < 365 else "child"
    if unit == "weeks":
        return "infant" if value < 52 else "child"
    if unit == "months":
        return "infant" if value < 12 else "child"
    return "infant" if value < 1 else "child" if value < 18 else "adult"


def _number_phrase(toks: list[str], i: int) -> tuple[float, int] | None:
    """Hebrew number phrase at toks[i]: digits, or compound words —
    "עשרים ושלושה" (23), "ארבעים וחמש" (45), "מאה ועשרים" (120),
    "שמונה עשרה" (18). Returns (value, next_index)."""
    def word(j: int) -> str:
        t = toks[j] if j < len(toks) else ""
        return t[1:] if len(t) > 2 and t[0] == "ו" and t[1:] in _NUM_WORDS else t
    if i >= len(toks):
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", toks[i]):
        return float(toks[i]), i + 1
    w = word(i)
    if w == "חצי":
        return 0.5, i + 1
    if w not in _NUM_WORDS:
        return None
    # Teens: <ones> עשר/עשרה (אחד עשר = 11, שמונה עשרה = 18).
    if w in _TEEN_ONES and i + 1 < len(toks) and word(i + 1) in {"עשר", "עשרה"}:
        return 10 + _TEEN_ONES[w], i + 2
    value, j = _NUM_WORDS[w], i + 1
    # Compound: hundreds/tens joined by ו to a smaller part (מאה ועשרים,
    # עשרים ושלושה). Only descend: 20+3 yes, 3+20 is not a number phrase.
    while j < len(toks):
        nxt = word(j)
        if nxt in _NUM_WORDS and toks[j].startswith("ו") and _NUM_WORDS[nxt] < value \
                and value >= 20:
            part = _NUM_WORDS[nxt]
            j += 1
            if part in _TEEN_ONES and j < len(toks) and word(j) in {"עשר", "עשרה"}:
                part, j = 10 + part, j + 1
            value += part
        else:
            break
    return value, j


def _clause_age(toks: list[str]) -> str | None:
    """Age group stated in ONE clause: unit AND value decide, compound
    number words included ("בן עשרים ושלושה ימים" is an infant)."""
    for i, t in enumerate(toks):
        if t not in {"בן", "בת", "גיל"}:
            continue
        rest = toks[i + 1:]
        if rest and rest[0] in _UNITS:  # בן חודש / בן שבועיים / בת שנה
            unit = _UNITS[rest[0]]
            if unit.endswith("2"):
                return _age_group(2, unit[:-1])
            return _age_group(1, unit)
        parsed = _number_phrase(toks, i + 1)
        if not parsed:
            continue
        value, j = parsed
        # "בן חמישה וחצי חודשים": the half may precede the unit.
        if j < len(toks) and toks[j] in {"וחצי", "חצי"}:
            value += 0.5
            j += 1
        unit = _UNITS.get(toks[j]) if j < len(toks) else None
        if unit and unit.endswith("2"):
            unit = unit[:-1]
        if j + 1 < len(toks) and toks[j + 1] in {"וחצי", "חצי"}:
            value += 0.5
        return _age_group(value, unit)
    if any(t in {"חצי"} for t in toks) and "שנה" in toks:
        return "infant"
    bare = set(toks) | {t[1:] for t in toks if len(t) > 2 and t[0] in "הלבמ"}
    if bare & _INFANT:
        return "infant"
    if bare & _CHILD:
        return "child"
    if bare & _ADULT:
        return "adult"
    return None


# Shared with the static engine by build_site.py. The recovery path admits
# only complete, recognized statements, not a substring like "נושם כרגיל"
# inside a question, a report about someone else, or a qualified claim.
BREATHING_SAFETY = {
    "currentLoss": r"(?:מחוסר|מחוסרת|חסר|חסרת) הכרה|מעולף|מעולפת|לא מתעורר(?:ת)?|הפסיק(?:ה)? להגיב",
    "loss": r"איבד(?:ה)? (?:את )?(?:ה)?הכרה|אובדן (?:ה)?הכרה|איבוד (?:ה)?הכרה|חוסר הכרה|התמוטט(?:ה)?",
    "regained": r"(?<!לא )(?:התעורר(?:ה)?|שב(?:ה)? להכרה|חזר(?:ה)? להכרה)(?![א-ת])",
    "normalMale": r"נושם (?:כרגיל|רגיל|תקין|באופן תקין|בצורה תקינה)",
    "normalFemale": r"נושמת (?:כרגיל|רגיל|תקין|תקינה|באופן תקין|בצורה תקינה)",
    "lossMale": r"לא מגיב|לא מתעורר|הפסיק להגיב|מחוסר הכרה|חסר הכרה|מעולף|איבד (?:את )?(?:ה)?הכרה|התמוטט",
    "lossFemale": r"לא מגיבה|לא מתעוררת|הפסיקה להגיב|מחוסרת הכרה|חסרת הכרה|מעולפת|איבדה (?:את )?(?:ה)?הכרה|התמוטטה",
    "lossNeutral": r"(?:אובדן|איבוד|חוסר) (?:ה)?הכרה",
    "alcoholMale": r"שתה (?:(?:המון|הרבה) )?אלכוהול|מקיא",
    "alcoholFemale": r"שתתה (?:(?:המון|הרבה) )?אלכוהול|מקיאה",
    "uncertainty": r"(?:^|[^א-ת])(?:אולי|ספק|כנראה|ייתכן|יתכן|נראה|נדמה|אם|האם|לא בטוח(?:ה)?|לא ברור|לא יודע(?:ת)?)(?![א-ת])|[?？]",
    "extraAbnormal": (r"(?:^|[^א-ת])ו?(?:נושם|נושמת) (?:לא כרגיל|לאט|בקושי)(?![א-ת])"
                      r"|לא (?:נושם|נושמת) כרגיל|(?:^|[^א-ת])(?:ו?עם )?ו?חרחור(?:ים)?(?![א-ת])"
                      r"|נשימ(?:ה|ות) לא (?:סדיר(?:ה|ות)|תקינ(?:ה|ות))"
                      r"|פעם (?:בכמה|כל|בדקה|בדקות)|הפסקות (?:ארוכות|בנשימה)"),
    "otherPerson": r"(?:^|[^א-ת])ו?(?:אחות[הוי]|אחי[הו]|חבר(?:ה|תו|תה|ו)|מישהו אחר|מישהי אחרת|האדם השני)(?![א-ת])",
    "sideLying": r"על (?:הצד|צד (?:ימין|שמאל)|ציד[הוםן])|תנוחת התאוששות",
    "dispatcherBody": ("חייגו מיד 101. בדקו מיד אם האדם מגיב ונושם כרגיל ודווחו למוקד. "
                       "אם האדם אינו מגיב ואינו נושם כרגיל, התחילו החייאה לפי הנחיות המוקד."),
    "arrestNote": " נשימה לא רגילה, כולל נשימות גסיסה, עלולה להעיד על דום לב.",
    "sideCondition": "ההנחיה להשכיב על הצד מתאימה רק אם ברור שהאדם נושם כרגיל כרגע. אם יש ספק, פעלו לפי הנחיות מוקד 101.",
}



def _clause_breathing(text: str) -> dict:
    """Breathing state of one clause. Absent needs the negation bound to the
    breathing verb itself: "לא מגיבה ונושמת" is breathing, not absent —
    the לא belongs to מגיבה. Normal breathing suppresses difficulty only
    inside its own clause."""
    toks = _tokens(text)
    idx = lambda words: [i for i, t in enumerate(toks) if t in words]
    neg, ability = idx(_NEG), idx(_ABILITY)
    bverb, bnoun, air, intake = idx(_BREATH_VERB), idx(_BREATH_NOUN), idx(_AIR), idx(_INTAKE)
    breath = bverb + bnoun
    # Explicitly normal breathing is a stricter claim than "some breathing
    # was mentioned": only this may open the recovery-position gate for an
    # unresponsive person. Plain "נושמת" says nothing about regularity.
    explicit_normal = bool(
        re.search(r"(?<!לא )(נושם|נושמת|נושמים|נושמות) (כרגיל|רגיל|בסדר|תקין|תקינה|טוב)", text)
        or re.search(r"נשימה (רגילה|תקינה|סדירה)|נשימות (רגילות|תקינות|סדירות)", text))
    normal = bool(re.search(r"(אין|בלי|ללא) (לי |לו |לה )?(שום )?(קושי|קוצר)", text)
                  or re.search(r"לא קשה (לי |לו |לה )?לנשום", text)
                  or explicit_normal)
    # Abnormal breathing (slow/heavy/gasping): in an unresponsive person
    # this can be agonal breathing in cardiac arrest — it is NOT normal
    # breathing and must never route to the recovery position.
    abnormal = bool(
        _near(bverb, idx({"לאט", "בקושי", "בכבדות"}), 3)
        or _near(bnoun, idx({"איטית", "איטיות", "כבדה", "כבדות", "שטחית", "שטחיות",
                             "מאומצת", "מאומצות", "חרחורים", "חטופה", "חטופות",
                             "רדודה", "רדודות", "חלשה", "חלשות", "לא־סדירות",
                             "לא סדירות"}), 2)
        or re.search(r"חרחורי גסיסה|נשימות גסיסה|מתנשף בכבדות|מתנשפת בכבדות", text)
        or (breath and re.search(BREATHING_SAFETY["extraAbnormal"], text)))
    if abnormal:
        normal = False
        explicit_normal = False
    absent = False
    for i in bverb:
        if toks[i] == "לנשום":
            continue
        # לא/אינו directly before the verb, optionally via an adverb
        # (לא ממש נושמת); a negation bound to another verb does not count.
        if (i > 0 and toks[i - 1] in _NEG) or (
                i > 1 and toks[i - 2] in _NEG
                and toks[i - 1] in {"ממש", "בכלל", "כבר", "יותר", "כמעט"}):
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
        or _near(bnoun, idx({"קשה", "כבדה", "מאומצת", "שטחית", "מהירה",
                             "חטופות", "רדודות", "חלשות"}), 2)
        or abnormal
        or _near(bverb, idx({"לאט", "בקושי"}), 2)
        or _near(idx({"אין", "חסר", "חסרה", "נגמר", "נגמרה"}), air, 3)
        or _near(idx({"לא"}), idx({"נכנס", "נכנסת"}), 2) and _near(idx({"נכנס", "נכנסת"}), air, 3)
        or bool(idx(_CHOKING)) and not _negated_before(toks, _CHOKING))
    if normal and not absent and not abnormal:
        difficulty = False
    # Breathing present: a present-tense breath verb that is not negated
    # and not the object of a negated ability ("לא מצליח לנשום").
    present = any(toks[i] != "לנשום" and not (i > 0 and toks[i - 1] in _NEG)
                  for i in bverb) and not absent
    positive = bool(ability and not neg_ability
                    and (_near(ability, breath, 5)
                         or (_near(ability, intake, 4) and _near(intake, air, 3))))
    return {"absent": absent, "unable": bool(unable), "difficulty": bool(difficulty),
            "abnormal": bool(abnormal), "explicit_normal": bool(explicit_normal),
            "present": bool(present or positive), "normal": bool(normal or positive),
            "choking": bool(idx(_CHOKING)) and not _negated_before(toks, _CHOKING)}


def _negated_before(toks: list[str], words: set[str]) -> bool:
    """True when every occurrence of `words` is negated just before it:
    "אין לו אסתמה" / "בלי משאף" do not state the cause."""
    hits = [i for i, t in enumerate(toks) if t in words]
    if not hits:
        return False
    neg = [i for i, t in enumerate(toks) if t in _NEG]
    filler = {"לי", "לו", "לה", "שום", "סימן", "סימני", "של", "כל", "אף",
              "ממש", "בכלל", "איזה", "איזו", "היסטוריה", "רקע", "עבר",
              "אבחנה", "אבחון", "סיפור"}
    return all(any(0 < i - j <= 3 or (0 < i - j <= 6
                   and all(t in filler for t in toks[j + 1:i]))
                   for j in neg) for i in hits)


# Cause words -> the cards they would select. A cause stated only negated
# for the patient ("אין לי אלרגיה") must not display that cause's card.
CAUSE_CARDS = [
    ({"אלרגיה", "אלרגי", "אלרגית", "אנפילקסיס", "אפיפן"}, {"allergy-1", "epipen-1"}),
    ({"חרדה", "פאניקה"}, {"anxiety-1"}),
    ({"אסתמה", "משאף", "ספייסר"}, {"asthma-1", "asthma-spacer"}),
]


def _stated(toks: list[str], words: set[str]) -> bool:
    """Cause mentioned and not (only) negated: "אין לו אסתמה" states nothing."""
    return bool(set(toks) & words) and not _negated_before(toks, words)


OTHER_EMERGENCY_PATTERNS = [
    r"טובעת", r"התחשמלה", r"כאב בחזה", r"לחץ בחזה", r"דימום.*לא נעצר",
    r"טובע", r"שוקע", r"קטיעה|נקטע", r"להתאבד|רוצה למות", r"התחשמל", r"מכת חום", r"פרכוס", r"שבץ", r"הכשת", r"עקרב", r"אלרגית קשה", r"הכיש", r"תתאבד", r"שפתיים.*נפח|נפיחות.*אלרגיה", r"הרעלה", r"חבלת ראש", r"בלע[א-ת]*.{0,24}סוללת כפתור|סוללת כפתור.{0,24}(?:נבלע|בלע[א-ת]*|בפה)", r"פחמן חד", r"מנת יתר", r"אובדנ", r"דימום בהריון",
]

# --- Patient binding ---------------------------------------------------------
# Attributes (age, breathing, consciousness, cause) are decided per clause
# and bound to the person that clause is about. Clauses about another
# person never donate their age/symptoms/cause to the patient; when the
# binding is doubtful (two distressed people, conflicting ages/states),
# the decision core falls back to banner + generic guidance.
_PERSON_NOUNS = {  # token -> (gender, age group or None)
    "תינוק": ("m", "infant"), "תינוקת": ("f", "infant"), "תינוקות": ("p", "infant"),
    "ילד": ("m", "child"), "ילדה": ("f", "child"), "פעוט": ("m", "child"),
    "פעוטה": ("f", "child"), "ילדים": ("p", "child"), "קטין": ("m", "child"),
    "מבוגר": ("m", "adult"), "מבוגרת": ("f", "adult"), "אדם": ("m", "adult"),
    "איש": ("m", "adult"), "אישה": ("f", "adult"), "גבר": ("m", "adult"),
    "בעלי": ("m", "adult"), "אשתי": ("f", "adult"), "אבא": ("m", "adult"),
    "אמא": ("f", "adult"), "סבא": ("m", "adult"), "סבתא": ("f", "adult"),
    "קשיש": ("m", "adult"), "קשישה": ("f", "adult"), "בחור": ("m", "adult"),
    "בחורה": ("f", "adult"), "הרה": ("f", "adult"),
    "בן": ("m", None), "בת": ("f", None),  # הבן שלי: identity, age unknown
}
_SUBJECT_SPLIT = re.compile(
    r"(?:^|\s)(?:אבל|אך)(?=\s|$)|[.;!?،,]"
    r"|\s+ו(?=(?:הוא|היא|הם|הן|אני|הילד|הילדה|התינוק|התינוקת|האישה|האיש|הגבר"
    r"|המבוגר|המבוגרת|הבן|הבת|אבא|אמא|סבא|סבתא|בעלי|אשתי)(?:\s|$))"
    r"|\s+ו(?=ל?(?:ילד|ילדה|תינוק|תינוקת|אישה|איש|גבר|מבוגר|מבוגרת|פעוט|פעוטה"
    r"|קשיש|קשישה)(?:\s|$))")


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in _SUBJECT_SPLIT.split(text) if c and c.strip()]


def _clause_subject(toks: list[str]) -> tuple[str, str] | None:
    """(identity, gender) the clause is about, or None. An age expression
    (בן 8 / בת חודשיים) is a subject; הבן שלי is a son of unknown age."""
    for i, t in enumerate(toks):
        bare = t[1:] if len(t) > 2 and t[0] in "הלבמ" and t[1:] in _PERSON_NOUNS else t
        if t == "אני":
            return "self", "?"
        if t in {"הוא", "היא", "הם", "הן"}:
            return "pron", {"הוא": "m", "היא": "f"}.get(t, "p")
        if bare in _PERSON_NOUNS:
            if bare in {"בן", "בת"} and _clause_age(toks[i:]) is None \
                    and not (i + 1 < len(toks) and toks[i + 1] in {"שלי", "שלו", "שלה"}):
                continue  # בן as in בן־אדם / stray: not a person mention
            return bare, _PERSON_NOUNS[bare][0]
    for t in toks:  # dative patient: יש לי/לו/לה ...
        if t in {"לי", "לו", "לה"}:
            return ("self", "?") if t == "לי" else ("pron", "m" if t == "לו" else "f")
    return None


def _clause_state(text: str) -> dict:
    toks = _tokens(text)
    neg = [i for i, t in enumerate(toks) if t in _NEG]
    current_loss = bool(
        any(toks[i] in {"מגיב", "מגיבה", "מגיבים"} and any(0 < i - j <= 2 for j in neg)
            for i in range(len(toks)))
        or re.search(BREATHING_SAFETY["currentLoss"], text)
        or _near([i for i, t in enumerate(toks) if t in {"אין", "בלי", "ללא"}],
                 [i for i, t in enumerate(toks) if t == "דופק"], 2))
    losses = list(re.finditer(BREATHING_SAFETY["loss"], text))
    recoveries = list(re.finditer(BREATHING_SAFETY["regained"], text))
    # A later recovery can resolve a past loss. It cannot erase a separate
    # current report of unresponsiveness, even within the same clause.
    unconscious = current_loss or bool(losses and (
        not recoveries or losses[-1].start() > recoveries[-1].start()))
    responsive = (not unconscious and any(
        t in {"מגיב", "מגיבה", "מגיבים", "בהכרה", "ער", "ערה"}
        and not (i > 0 and toks[i - 1] in _NEG) for i, t in enumerate(toks)
    )) or bool(recoveries and (current_loss or not unconscious))
    causes = {next(iter(ids)) for words, ids in CAUSE_CARDS if _stated(toks, words)}
    neg_causes = {next(iter(ids)) for words, ids in CAUSE_CARDS
                  if set(toks) & words and _negated_before(toks, words)}
    other = any(re.search(p, text) for p in OTHER_EMERGENCY_PATTERNS)
    # Severe bleeding stated as happening now (not a how-to question):
    # "מדמם ממש חזק והוא לא עוצר" / "אני מאבד המון דם" -> banner + bleeding.
    severe_bleeding = bool(re.search(
        r"(מדמם|מדממת|דימום).{0,20}(חזק|כבד|כבדה|המון|הרבה|רב|לא עוצר|לא נעצר|שלא נעצר"
        r"|שלא עוצר|לא מפסיק|שלא מפסיק|ממשיך|ממש|משפריץ|זורם)|מאבד(ת)? (המון |הרבה |רב )?דם"
        r"|דם (המון|הרבה|רב|זורם|משפריץ)", text)) \
        and not re.match(r"\s*(איך|מה עושים|כיצד)", text)
    asthma = "אסתמה" in toks and not _negated_before(toks, {"אסתמה"})
    return {"text": text, "subject": _clause_subject(toks), "age": _clause_age(toks),
            "breathing": _clause_breathing(text), "unconscious": unconscious,
            "responsive": responsive, "causes": causes, "neg_causes": neg_causes,
            "other": other, "severe_bleeding": severe_bleeding, "asthma": asthma,
            "pregnant": bool(set(toks) & _PREGNANT)}


def _patients(text: str) -> list[dict]:
    """Merge clauses into person candidates; a clause joins the most recent
    compatible person, otherwise it starts a new candidate."""
    people: list[dict] = []
    for clause in _clauses(text) or [text]:
        st = _clause_state(clause)
        subj = st["subject"]
        target = None
        if subj is None:
            target = people[-1] if people else None
        elif subj[0] == "pron":
            for p in reversed(people):
                if p["identity"] != "self" and p["gender"] in {subj[1], "?", "p"}:
                    target = p
                    break
        elif subj[0] == "self":
            target = next((p for p in people if p["identity"] == "self"), None)
        else:  # person noun: same noun, or a pronoun of matching gender
            for p in reversed(people):
                if p["identity"] == subj[0] or (
                        p["identity"] == "pron" and p["gender"] == subj[1]):
                    target = p
                    break
        if target is None:
            target = {"identity": subj[0] if subj else "unknown",
                      "gender": subj[1] if subj else "?", "clauses": []}
            people.append(target)
        elif subj and subj[0] not in {"pron", "self"}:
            target["identity"], target["gender"] = subj
        target["clauses"].append(st)
    # "הילד והתינוק לא נושמים ולא מגיבים": a bare person clause joined by ו
    # to a plural-verb distress clause means BOTH are patients -> doubt.
    for prev, cur in zip(people, people[1:]):
        c0 = prev["clauses"][0] if len(prev["clauses"]) == 1 else None
        bare = bool(c0) and not c0["unconscious"] and not c0["causes"] \
            and not any(c0["breathing"].values()) \
            and prev["identity"] not in {"pron", "self", "unknown"}
        plural = any(t in {"נושמים", "נושמות", "מגיבים", "נחנקים"}
                     for c in cur["clauses"] for t in _tokens(c["text"]))
        if bare and plural:
            cur["plural_conjunction"] = True
    for p in people:
        ages = {c["age"] for c in p["clauses"] if c["age"]}
        p["age"] = ages.pop() if len(ages) == 1 else None
        p["age_conflict"] = len(ages) > 1
        b = [c["breathing"] for c in p["clauses"]]
        p["absent"] = any(x["absent"] for x in b)
        p["unable"] = any(x["unable"] for x in b)
        p["difficulty"] = any(x["difficulty"] for x in b)
        p["abnormal"] = any(x["abnormal"] for x in b)
        p["present"] = any(x["present"] for x in b)
        p["normal"] = any(x["normal"] for x in b)
        p["explicit_normal"] = any(x["explicit_normal"] for x in b) and not p["abnormal"]
        p["choking"] = any(x["choking"] for x in b)
        p["unconscious"] = any(c["unconscious"] for c in p["clauses"])
        p["responsive"] = any(c["responsive"] for c in p["clauses"])
        p["other"] = any(c["other"] for c in p["clauses"])
        p["severe_bleeding"] = any(c["severe_bleeding"] for c in p["clauses"])
        p["asthma"] = any(c["asthma"] for c in p["clauses"])
        p["pregnant"] = any(c["pregnant"] for c in p["clauses"])
        p["causes"] = set().union(*(c["causes"] for c in p["clauses"]))
        p["neg_causes"] = set().union(*(c["neg_causes"] for c in p["clauses"])) - p["causes"]
        p["breathing_distress"] = p["absent"] or p["unable"] or p["difficulty"]
        p["distress"] = (p["breathing_distress"] or p["unconscious"] or p["other"]
                         or p["severe_bleeding"])
        # Contradictory states for one person (absent AND breathing normally,
        # responsive AND unresponsive) are doubt, not a specific card.
        p["conflict"] = bool(p.get("plural_conjunction") or p["age_conflict"]
                             or (p["absent"] and (p["normal"] or p["present"])
                                 and not p["unable"] and not p["difficulty"])
                             or (p["unconscious"] and p["responsive"])
                             or (p["abnormal"] and p["normal"]))
        p["text"] = " ".join(c["text"] for c in p["clauses"])
    return people


def _unclear_subject(patient: dict) -> bool:
    # A new explicit noun might introduce someone else even when its gender
    # or wording matches the current candidate. Anaphoric pronouns are OK.
    seen_mention = False
    for clause in patient["clauses"]:
        subject = clause["subject"]
        if subject:
            if seen_mention and subject[0] not in {"pron", "self"}:
                return True
            seen_mention = True
    return False


def _clearly_normal_breathing(text: str, patient: dict) -> bool:
    """Require a present-tense claim about one person and no extra wording
    that could qualify it. Unknown free-text constructions fail closed."""
    if _unclear_subject(patient) or re.search(BREATHING_SAFETY["uncertainty"], text):
        return False
    genders = {patient["gender"]} - {"?"}
    normal = False
    for clause in patient["clauses"]:
        words = clause["text"].split()
        if len(words) > 1 and _clause_subject(_tokens(words[0])) is not None:
            words.pop(0)
        # Join known statements with the Hebrew conjunction, which attaches
        # to the next word; do not accept an unparsed modifier or subject.
        statements = re.split(r"\s+ו(?=(?:נושם|נושמת|לא|מקיא|מקיאה|שתה|שתתה)(?:\s|$))",
                              " ".join(words))
        for stmt in statements:
            stmt = re.sub(r"^(?:עכשיו|כרגע) | (?:עכשיו|כרגע)$", "", stmt)
            if re.fullmatch(BREATHING_SAFETY["normalMale"], stmt):
                normal = True
                genders.add("m")
            elif re.fullmatch(BREATHING_SAFETY["normalFemale"], stmt):
                normal = True
                genders.add("f")
            elif any(re.fullmatch(BREATHING_SAFETY[k], stmt) for k in ("lossMale", "alcoholMale")):
                genders.add("m")
            elif any(re.fullmatch(BREATHING_SAFETY[k], stmt) for k in ("lossFemale", "alcoholFemale")):
                genders.add("f")
            elif not re.fullmatch(BREATHING_SAFETY["lossNeutral"], stmt):
                return False
    return normal and len(genders) == 1 and "p" not in genders


CPR_BY_AGE = {"infant": "cpr-infant", "child": "cpr-child", "adult": "cpr-1"}


def _breathing_gate(text: str, state: dict, exact_id: str | None = None) -> str:
    """Decide what routing is safe before selecting any condition card."""
    # An exact CPR topic title is an educational lookup, not a report of
    # a patient who is currently unresponsive. This never permits side-lying.
    if exact_id in CPR_BY_AGE.values():
        return "ordinary"
    if state["ambiguous"] and (state["breathing"] or state["unconscious"]):
        return "dispatcher"
    if state["unconscious"] and state["absent"] and not (
            state["abnormal"] or state["explicit_normal"] or state["responsive"] or state["unclear_subject"]
            or re.search(BREATHING_SAFETY["uncertainty"], text)
            or re.search(BREATHING_SAFETY["otherPerson"], text)):
        return "absent"
    if state["clearly_normal"] and not (state["breathing"] or state["responsive"]
                                        or state["ambiguous"]):
        return "normal"
    if state["unconscious"]:
        return "dispatcher"
    return "ordinary"


def negated_card_ids(text: str) -> set[str]:
    """Cards of causes negated for every person they were mentioned for,
    and stated for none: another person's stated cause is not blocked."""
    people = _patients(text)
    stated = set().union(*(p["causes"] for p in people)) if people else set()
    out: set[str] = set()
    for words, ids in CAUSE_CARDS:
        if ids & {c for p in people for c in p["neg_causes"]} \
                and not (ids & stated):
            out |= ids
    return out


def detect_distress(text: str) -> dict:
    """Patient-bound emergency state, decided before any retrieval."""
    people = _patients(text)
    distressed = [p for p in people if p["distress"]]
    ambiguous = len(distressed) > 1
    patient = distressed[0] if len(distressed) == 1 else None
    if patient is None and not ambiguous:
        # No distress: bind age/cause to the single mentioned person, if any.
        named = [p for p in people if p["age"] or p["causes"] or p["normal"]
                 or p["present"]]
        patient = named[0] if len(named) == 1 else None
        ambiguous = len(named) > 1 and len({p["age"] for p in named if p["age"]}) > 1
    if patient is not None:
        breathing = patient["breathing_distress"]
        return {"emergency": bool(patient["distress"] or patient["asthma"]), "breathing": breathing,
                "absent": patient["absent"], "abnormal": patient["abnormal"],
                "difficulty": patient["difficulty"], "unable": patient["unable"],
                "severe_bleeding": patient["severe_bleeding"],
                "unconscious": patient["unconscious"],
                "present": patient["present"], "explicit_normal": patient["explicit_normal"],
                "clearly_normal": len(people) == 1 and _clearly_normal_breathing(text, patient),
                "unclear_subject": _unclear_subject(patient),
                "responsive": patient["responsive"],
                "age": None if patient["conflict"] else patient["age"],
                "pregnant": patient["pregnant"],
                "normal_breathing": bool(patient["normal"] and not breathing
                                         and not patient["unconscious"]),
                "ambiguous": bool(patient["conflict"]), "patient_text": patient["text"]}
    return {"emergency": bool(distressed), "breathing": any(p["breathing_distress"] for p in distressed),
            "absent": any(p["absent"] for p in distressed),
            "abnormal": any(p["abnormal"] for p in distressed),
            "difficulty": any(p["difficulty"] for p in distressed),
            "unable": any(p["unable"] for p in distressed),
            "severe_bleeding": any(p["severe_bleeding"] for p in distressed),
            "unconscious": any(p["unconscious"] for p in distressed),
            "present": False, "explicit_normal": False, "clearly_normal": False, "unclear_subject": False, "responsive": False, "age": None, "pregnant": False,
            "normal_breathing": False, "ambiguous": ambiguous,
            "patient_text": text}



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
                 "trapped-earthquake", "smoke-1", "lightning-1",
                 "road-crash-witness", "child-hot-car", "fever-rash-red-flags", "acute-pain-red-flags"}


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


# Shared with the static engine. High-risk phrases are routed before fuzzy
# retrieval and never mapped to an unrelated diagnosis or video.
# Match a whole Celsius reading next to the word for fever. The age and
# emergency conditions are checked separately before this can select a card.
_FEVER_CELSIUS = r"(?<![0-9.,])(?:3[89]|4[0-9])(?:[.,][0-9]+)?(?![0-9]|[.,][0-9]|\s*°?\s*[Ff]|\s*מעלות\s+פרנהייט)"

QUERY_SAFETY = {
    "urgentPatterns": [
        r"(?:[בלש]|ו)?(?:תאונת|תאונות) (?:ה)?דרכים|(?:תאונת|תאונה עם) (?:רכב|אופניים|אופנוע|קורקינט)|(?:נדרס|נדרסה|דרסו|נפגעתי) (?:על ידי |מ)?(?:אוטו|רכב)|נדרס|נדרסה|נדרסתי|(?:אוטו|רכב|מכונית|אופנוע) (?:דרס|דרסה|פגע|פגעה)",
        r"(?:נ(?:נע|עו)ל|נלכד|נשכח|נתקע|לכוד|השאירו|נשאר לבד)[א-ת]*(?: [א-ת]+){0,4} (?:ב|בתוך )?(?:רכב|מכונית|אוטו)|(?:ב)?(?:רכב|מכונית|אוטו)(?: [א-ת]+){0,4} (?:נ(?:נע|עו)ל|נלכד|נשכח|נתקע|לכוד|לבד)[א-ת]*",
        r"(?:כאבי? ראש|כואב (?:לי |לו |לה )?(?:ה)?ראש)(?: [א-ת]+){0,5} (?:פתאומי[א-ת]*|בפתאומיות|פתאום|חזק[א-ת]*|עז[אה]?|חריג[אה]?|הכי (?:חזק|גרוע))|(?:פתאום|פתאומי|בפתאומיות) (?:[א-ת]+ ){0,4}(?:כאבי? ראש|כואב (?:לי |לו |לה )?(?:ה)?ראש)",
        r"(?:ו?פריח[הת]|(?:ו?נקוד|ו?כתמ)[א-ת]*)(?: [א-ת]+){0,7} (?:סגול[א-ת]*|(?:(?:ש)?לא (?:נעלמ|דועכ)[א-ת]*))(?: [א-ת]+){0,4}(?= |$)|חום(?: [א-ת]+){0,5} ו?(?:קשיון עורף|נוקשות (?:בצוואר|בעורף))",
        r"כאב(?:י)?(?: (?:פתאומי[א-ת]*|חזק[א-ת]*|עז[אה]?|חמור[אה]?|ו?חזק[א-ת]*)){1,4} ב(?:ה)?ב?טן|(?:כאבי? (?:בטן|בבטן)|כואב(?:ת)? (?:לי |לו |לה )?הבטן)(?: [א-ת]+){0,4} (?:חזק[א-ת]*|עז[אה]?|חמור[אה]?|פתאומי[א-ת]*|בפתאומיות|פתאום|בלתי נסבל[א-ת]*)|(?:פתאום|פתאומי|בפתאומיות) (?:[א-ת]+ ){0,4}(?:כאבי? בטן|כואב(?:ת)? (?:לי |לו |לה )?הבטן)",
    ],
    # Indices refer to urgentPatterns above. These are explicit routes, not
    # broad keyword matches; unrelated or ambiguous topics still fail closed.
    "scenarioRoutes": {
        "emergency-first-minute": {
            "extra": r"(?:איך|האם|מתי) (?:ניגשים|ניגש|מתקרבים|עוזרים) (?:[א-ת]+ ){0,3}(?:בזירה מסוכנת|לזירה|לנפגע)|(?:[בה])?דקה הראשונה (?:באירוע|במקרה|של (?:אירוע|מקרה)) חירום|בטיחות (?:ה)?זירה|מה עושים (?:קודם|בהתחלה) (?:במצב|באירוע|במקרה) חירום",
        },
        "road-crash-witness": {"urgent": [0], "extra": r"(?:ראיתי|הייתי עד(?:ה)? ל|יש) (?:[א-ת]+ ){0,2}(?:תאונה בכביש|תאונה בין רכבים)"},
        "child-hot-car": {
            "urgent": [1],
            "extra": r"(?:כלוא[אה]?|נתפס[אה]?|נשאר[אה]? לבד) (?:[א-ת]+ ){0,2}(?:ברכב|באוטו|במכונית)|(?:ראיתי|מצאתי) (?:[א-ת]+ ){0,3}(?:ברכב|באוטו|במכונית) (?:חם|לבד|נעול)",
            "required": r"[הו]?(?:ילד(?:ה|ים|ות)?|תינוק(?:ת|ות)?|פעוט(?:ה|ות)?|קטין(?:ה)?)",
        },
        "fever-rash-red-flags": {
            "urgent": [3],
            "extra": r"חום (?:[א-ת]+ ){0,4}(?:ו?הידרדרות מהירה|ו?קשה להעיר|ו?פריחה [א-ת]+ שלא נעלמת בלחיצה)|(?:אי אפשר|קשה) להעיר (?:[א-ת]+ ){0,4}(?:עם|ויש) חום",
        },
        "acute-pain-red-flags": {"urgent": [2, 4]},
    },
    "scenarioNegation": r"(?:לא (?:הייתה|היתה|היה|קרתה|קרה)|אין) (?:[א-ת]+ ){0,2}(?:תאונת דרכים|פריחה|כאב ראש|כאב בטן)|לא (?:נעול[אה]?|נשכח[אה]?|ננעל[אה]?) (?:ברכב|באוטו|במכונית)|(?:כאבי? (?:ראש|בטן)) (?:[א-ת]+ ){0,2}לא (?:חזק[אה]?|פתאומי[אה]?)",
    "youngInfantFever": r"(?:תינוק(?:ת)? (?:בן|בת) (?:חודשיים|חודש|(?:[12]|אחד|אחת|שני|שתי) חודשים?|(?:[1-8]|אחד|אחת|שני|שתי|שלושה|שלוש|ארבעה|ארבע|חמישה|חמש|שישה|שש|שבעה|שבע|שמונה) שבועות?))(?![א-ת])",
    "temperature": rf"(?:(?<!אין )(?<!בלי )(?<!ללא )חום\s*:?\s*(?:(?:גבוה\s+)?של\s+|(?:גבוה|כבר)\s+)?{_FEVER_CELSIUS}|(?<!אין ){_FEVER_CELSIUS}\s*(?:°\s*)?(?:[Cc]\s*)?(?:מעלות\s+(?:צלזיוס\s+)?)?חום)",
    "requiredContext": {
        "button-battery": r"בלע|נכנס[אה]? ל(?:ו |ה )?פה|בליעת|נבלע",
        "magnet-swallow": r"בלע|נכנס[אה]? ל(?:ו |ה )?פה|בליעת|נבלע",
        "swallowed-object": r"בלע|נכנס[אה]? ל(?:ו |ה )?פה|בליעת|נבלע",
    },
    "urgentTitle": "מצב דחוף — הנחיה כללית",
    "urgentBody": "לא נמצאה התאמה בטוחה לכרטיס במאגר. תארו למוקד מה קרה ומסרו מיקום מדויק. אל תיכנסו למקום שאינו בטוח.",
    "noMatchTitle": "אין התאמה בטוחה במאגר",
    "noMatchBody": "לא נמצאה הנחיה שמתאימה בביטחון לשאלה. לא יוצג כרטיס משוער. במצב חירום רפואי חייגו מיד {101} ופעלו לפי הנחיות המוקד.",
    "score": 0.33,
    "margin": 0.045,
    "singleScore": 0.43,
    "singleMaxDF": 3,
    "maxAnchorDF": 19,
    "shortAnchors": ["חשמל", "מכת", "כלב", "שן", "לסת", "גב", "אף", "ברק", "דם", "מוקד", "מדא"],
    "genericWords": "אוויר ימים מים אוכל גוף יד רגל ראש שריר ירך ילד ילדה תינוק תינוקת פעוט מבוגר אדם בן בת חום חזק כאב כאבים פתאום פתאומי פתאומית אחרי לפני נשימה טיפול חשד חדש נושא אני יש מאוד שלי שלו שלה מהיר כל עוד הרבה לא כן ממש איבר חריג משהו שאלה מקרה סרטון כתוב כתבי תכתוב תכתבי שיר ספר סיפור מתכון תרגם משחק חדשות מחיר קנייה",
    "aliases": {
        "burn-1": ["כוויה", "כוויה ביד"],
        "stroke-1": ["שבץ", "שבץ מוחי"],
        "aed-1": ["דפיברילטור"],
        "nosebleed-1": ["דימום מהאף", "דם מהאף"],
        "faint-1": ["התעלפות"],
        "cpr-infant": ["החייאה לתינוק", "החייאה לתינוקת"],
        "bleeding-1": ["איך עוצרים דימום חזק"],
    },
}


def _clean_phrase(text: str) -> str:
    return " ".join(re.findall(r"[א-תa-zA-Z0-9]+", text.lower()))


def _word_keys(text: str) -> set[str]:
    return {stem(x) for w in re.findall(r"[א-תa-zA-Z0-9]+", text.lower())
            if w not in STOPWORDS for x in SYNONYMS.get(w, w).split()}


_URGENT_PATTERNS = [re.compile(r"(?:^| )(?:" + p + r")(?= |$)")
                    for p in QUERY_SAFETY["urgentPatterns"]]
_GENERIC_KEYS = _word_keys(QUERY_SAFETY["genericWords"])


def _scenario_pattern(expr: str) -> re.Pattern:
    return re.compile(r"(?:^| )(?:" + expr + r")(?= |$)")


_SCENARIOS = {
    card_id: ([*(_URGENT_PATTERNS[i] for i in rule.get("urgent", [])),
               *([_scenario_pattern(rule["extra"])] if "extra" in rule else [])],
              _scenario_pattern(rule["required"]) if "required" in rule else None)
    for card_id, rule in QUERY_SAFETY["scenarioRoutes"].items()
}
_SCENARIO_NEGATION = _scenario_pattern(QUERY_SAFETY["scenarioNegation"])


def _scenario_card(text: str) -> str | None:
    if _SCENARIO_NEGATION.search(text):
        return None
    matches = [card_id for card_id, (patterns, required) in _SCENARIOS.items()
               if (not required or required.search(text)) and any(p.search(text) for p in patterns)]
    return matches[0] if len(matches) == 1 else None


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
        self.query_keys = {c.id: _word_keys(f"{c.topic} {c.title} {c.keywords}") for c in self.chunks}
        self.query_df = Counter(w for keys in self.query_keys.values() for w in keys)
        self.title_keys = {c.id: _word_keys(c.title) for c in self.chunks}

    def _confident(self, q: str, hits: list[tuple[Chunk, float]]) -> bool:
        if not hits:
            return False
        card, score = hits[0]
        if score < QUERY_SAFETY["score"]:
            return False
        if len(hits) > 1 and score - hits[1][1] < QUERY_SAFETY["margin"]:
            return False
        terms = _word_keys(q) - _GENERIC_KEYS
        # Hebrew stemming can reduce short concrete terms (e.g. שן). Allow
        # those only if the original spelling or a single attached prefix
        # is present, never because a different word stemmed to it.
        raw = set(_clean_phrase(q).split())
        short = {stem(w) for w in QUERY_SAFETY["shortAnchors"]
                 if w in raw or any(p + w in raw for p in "הבלמושכ")}
        anchors = {w for w in terms & self.query_keys[card.id]
                   if (len(w) >= 3 or w in short) and self.query_df[w] <= QUERY_SAFETY["maxAnchorDF"]}
        required = QUERY_SAFETY["requiredContext"].get(card.id)
        if required and not re.search(required, q):
            return False
        other_terms = terms - self.query_keys[card.id]
        if len(anchors) >= 2 and len(other_terms) <= 2 * len(anchors):
            return True
        # BM25 min-max gives even a weak best hit a boost. A lone term is
        # accepted only if it is an unusually specific title term and there
        # is real lexical support for the rest of the question.
        return (len(anchors) == 1 and score >= QUERY_SAFETY["singleScore"]
                and any(len(w) >= 3 and w in self.title_keys[card.id] and self.query_df[w] <= QUERY_SAFETY["singleMaxDF"]
                        for w in anchors)
                and len(other_terms) <= 1)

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
        if _stated(tok_list, {"אלכוהול", "שכרות"}):
            return "alcohol-poisoning"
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
        urgent_prefix = "⚠️ זה נשמע כמו חירום — חייגו מיד 101 ופעלו לפי הנחיות המוקד.\n"
        phrasing = _clean_phrase(q)
        exact = next((c for c in self.chunks if phrasing == _clean_phrase(c.title)), None)
        scenario_id = exact.id if exact and exact.id in _SCENARIOS else _scenario_card(phrasing)
        scenario = next((c for c in self.chunks if c.id == scenario_id), None)
        urgent = scenario_id in EMERGENCY_IDS or any(p.search(phrasing) for p in _URGENT_PATTERNS)
        emerg_prefix = urgent_prefix if d["emergency"] or urgent else ""
        gate = _breathing_gate(q, d, exact.id if exact else None)

        def dispatcher(arrest: bool = False) -> dict:
            body = BREATHING_SAFETY["dispatcherBody"]
            if arrest:
                body += BREATHING_SAFETY["arrestNote"]
            generic = next(c for c in self.chunks if c.id == "breathing-difficulty")
            return self._card_answer(generic, urgent_prefix, body=body)

        def side_lying(card: Chunk) -> bool:
            return bool(re.search(BREATHING_SAFETY["sideLying"], card.text))

        def deliver_card(card: Chunk, prefix: str, *, hits=None) -> dict:
            if not side_lying(card):
                return self._card_answer(card, prefix, hits=hits)
            if gate != "normal":
                return dispatcher()
            # Keep the precondition with the advice when the answer is copied
            # or read on its own, without changing the source corpus.
            body = f'{BREATHING_SAFETY["sideCondition"]} {card.text}'
            return self._card_answer(card, prefix, body=body, hits=hits)

        if gate == "dispatcher":
            return dispatcher(d["unconscious"])
        if gate == "absent":
            cpr = CPR_BY_AGE.get(d["age"])
            if not cpr:
                return dispatcher(True)
            card = next(c for c in self.chunks if c.id == cpr)
            return deliver_card(card, emerg_prefix, hits=self.retrieve(q, k=3))
        if self._matches(DIAGNOSIS_PATTERNS, q):
            return {"type": "refusal_diagnosis",
                    "text": emerg_prefix + "אני לא מאבחן ולא קובע מה יש לך. אם יש תסמינים מדאיגים פנה לרופא, ובחירום חייג 101.",
                    "citations": []}
        if self._matches(DOSAGE_PATTERNS, q):
            return {"type": "refusal_dosage",
                    "text": emerg_prefix + "אני לא ממליץ על תרופות או מינונים. שאל רופא או רוקח, ובחירום חייג 101.",
                    "citations": []}
        # When a road casualty is not responsive but is confirmed to breathe
        # normally, remain with the trauma guidance (no routine movement).
        explicit_scenario = not (d["severe_bleeding"] or d["breathing"] or d["unconscious"])
        road_with_normal_breathing = scenario_id == "road-crash-witness" and gate == "normal" and not d["severe_bleeding"]
        if scenario and (explicit_scenario or road_with_normal_breathing):
            return deliver_card(scenario, emerg_prefix)
        if urgent and explicit_scenario:
            return {"type": "emergency", "text": urgent_prefix + QUERY_SAFETY["urgentBody"],
                    "citations": [], "retrieved": []}
        if d["normal_breathing"] and not d["emergency"]:
            return {"type": "no_distress",
                    "text": "לא זוהתה מצוקה נשימתית מהניסוח. אם מופיע קושי בנשימה, כאב בחזה או החמרה — חייגו 101.",
                    "citations": [], "retrieved": []}
        if exact is not None:
            prefix = emerg_prefix or ("⚠️ זה נשמע כמו חירום — חייגו מיד 101 ופעלו לפי הנחיות המוקד.\n"
                                      if exact.id in EMERGENCY_IDS else "")
            return deliver_card(exact, prefix)
        if d["severe_bleeding"] and not (d["breathing"] or d["unconscious"]):
            card = next(c for c in self.chunks if c.id == "bleeding-1")
            return deliver_card(card, emerg_prefix)
        # The new scenario cards require their explicit route. Do not let
        # a stray symptom or word select them through nearest-neighbor rank.
        hits = [(c, sc) for c, sc in self.retrieve(q, k=3 + len(_SCENARIOS)) if c.id not in _SCENARIOS][:3]
        # 2) Breathing/unresponsive distress: specific card only with stated
        #    context; otherwise banner + generic guidance. Retrieval never
        #    guesses age, responsiveness, or an unrelated topic here.
        if d["breathing"] or d["unconscious"]:
            generic = next(c for c in self.chunks if c.id == "breathing-difficulty")
            specific = self._specific_context(d["patient_text"], d)
            if d["unconscious"] and gate == "normal" and specific not in {
                    "allergy-1", "alcohol-poisoning"}:
                if d["age"] == "infant":
                    body = ("התינוק אינו מגיב אך נושם. חייגו 101 מיד, שמרו נתיב אוויר "
                            "פתוח, עקבו אחר הנשימה ברציפות ופעלו לפי הנחיות המוקד; "
                            "אם הנשימה נפסקת או אינה רגילה — התחילו החייאה לפי המוקד.")
                    return self._card_answer(generic, emerg_prefix, body=body, hits=hits)
                card = next(c for c in self.chunks if c.id == "recovery-1")
                return deliver_card(card, emerg_prefix, hits=hits)
            # Cause context is patient-bound: only the patient's clauses
            # may select a cause card.
            if specific and specific != "generic":
                card = next(c for c in self.chunks if c.id == specific)
                return deliver_card(card, emerg_prefix, hits=hits)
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
        alias_id = next((key for key, aliases in QUERY_SAFETY["aliases"].items() if phrasing in aliases), None)
        if alias_id and alias_id not in neg_ids:
            alias = next((c for c in self.chunks if c.id == alias_id), None)
            if alias is not None:
                hits = [(alias, 1.0)]
        # The dedicated infant query is a temperature + explicit age, not a
        # speculative low-score interpretation of ordinary childhood fever.
        if re.search(QUERY_SAFETY["youngInfantFever"], phrasing) and re.search(QUERY_SAFETY["temperature"], q):
            infant = next((c for c in self.chunks if c.id == "infant-fever-young"), None)
            if infant is not None:
                alias_id, hits = infant.id, [(infant, 1.0)]
        out_of_scope = not ((hits and alias_id == hits[0][0].id) or self._confident(q, hits))
        if out_of_scope and neg_ids:
            return {"type": "no_condition",
                    "text": emerg_prefix + "מהניסוח לא צוין מצב שדורש הנחיה. אם מופיעים תסמינים או מצוקה — בחירום חייגו 101.",
                    "citations": [], "retrieved": []}
        if out_of_scope and d["emergency"]:
            return {"type": "emergency", "text": urgent_prefix + QUERY_SAFETY["urgentBody"],
                    "citations": [], "retrieved": []}
        if out_of_scope:
            return {"type": "refusal_out_of_scope",
                    "text": emerg_prefix + QUERY_SAFETY["noMatchBody"].replace("{101}", "101"),
                    "citations": [], "retrieved": []}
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
        emergency = d["emergency"] or urgent or (exact_title and top.id in EMERGENCY_IDS)
        prefix = urgent_prefix if emergency else ""
        if side_lying(top):
            return deliver_card(top, prefix, hits=hits)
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
