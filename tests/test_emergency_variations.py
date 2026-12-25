"""Automated emergency-variation tests for BOTH engines (Python + site JS).

Structural rule under test: distress detection is separate from retrieval.
Distress words -> 101 banner always, whatever retrieval finds. A specific
card only when the question states the context it needs (age group,
responsiveness, cause); otherwise banner + generic guidance. Negation is
handled: a positive ability statement is not distress.

Run: python tests/test_emergency_variations.py   (also pytest-compatible)
The JS half extracts the <script> from docs/index.html and drives answer()
in Node with a minimal DOM stub, so the published site is tested as-is.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.rag import FirstAidRAG  # noqa: E402

rag = FirstAidRAG()

# (question, banner_expected, card_id_or_title_substring_or_None, forbidden_substring)
# card check: Python retrieved[0].id; JS <h3> title. Title substrings below
# match both via TITLE_OF. None = no specific card required (refusal/normal).
CASES = [
    # --- the five reported breakages ---
    ("היא לא יכולה לקחת אוויר", True, "breathing-difficulty", "החייאה"),
    ("אני לא מצליח בכלל לנשום", True, "breathing-difficulty", "החייאה"),
    ("היא לא נושמת ולא מגיבה", True, "breathing-difficulty", "החייאה במבוגר"),
    ("למה אני לא מצליח לנשום אחרי ריצה", True, "breathing-difficulty", "שריר"),
    ("היא מצליחה להכניס אוויר", False, None, "מצב חירום"),
    # --- close paraphrases / modifiers / gender / person ---
    ("אני לא מצליח לנשום", True, "breathing-difficulty", "החייאה"),
    ("היא לא מצליחה להכניס אוויר", True, "breathing-difficulty", None),
    ("הוא לא יכול בכלל לקחת אוויר", True, "breathing-difficulty", None),
    ("לא נכנס לי אוויר", True, "breathing-difficulty", None),
    ("אין לי אוויר", True, "breathing-difficulty", None),
    ("קשה לי מאוד לנשום", True, "breathing-difficulty", None),
    ("היא מתקשה לנשום", True, "breathing-difficulty", None),
    ("יש לי קוצר נשימה", True, "breathing-difficulty", None),
    ("היא לא נושמת", True, "breathing-difficulty", "החייאה ב"),
    ("הוא הפסיק לנשום", True, "breathing-difficulty", "החייאה ב"),
    ("היא לא יכולה לקחת אוויר בגלל חייזרים", True, "breathing-difficulty", None),
    # --- negation / normal breathing: no banner ---
    ("אין לי קושי בנשימה", False, None, "מצב חירום"),
    ("היא נושמת כרגיל", False, None, "מצב חירום"),
    ("אני מצליח לנשום טוב", False, None, "מצב חירום"),
    ("לא קשה לי לנשום", False, None, "מצב חירום"),
    ("היא לא נושמת כרגיל", True, "breathing-difficulty", None),
    # --- age + responsiveness stated: specific CPR card ---
    ("תינוק לא נושם ולא מגיב", True, "cpr-infant", None),
    ("תינוק בן חודשיים לא נושם ולא מגיב", True, "cpr-infant", None),
    ("ילד בן חמש לא מגיב ולא נושם", True, "cpr-child", None),
    ("גבר לא נושם ולא מגיב ברחוב", True, "cpr-1", None),
    ("אדם לא נושם ולא מגיב", True, "cpr-1", None),
    ("החייאה במבוגר שלא מגיב", True, "cpr-1", None),  # exact topic title
    # --- stated cause: specific card preserved ---
    ("בעלי בלע חתיכת בשר ולא יכול לנשום או לדבר", True, "choking-adult", None),
    ("ילד נחנק, מה עושים?", True, "choking-child", None),
    ("התינוק שלי נחנק מחתיכת אוכל", True, "choking-infant", None),
    ("מישהו נחנק", True, "breathing-difficulty", "חנק במבוגר"),
    ("יש לי צפצופים וקשה לי לנשום, המשאף לא עוזר", True, "asthma-1", None),
    ("אחרי בוטנים השפתיים התנפחו וקשה לנשום", True, "allergy-1", None),
    # --- age parsing: unit AND value decide (years vs months) ---
    ("בן 70 לא נושם ולא מגיב", True, "cpr-1", "החייאה בילד"),
    ("בן שבעים לא נושם ולא מגיב", True, "cpr-1", "החייאה בילד"),
    ("בת 8 חודשים לא נושמת ולא מגיבה", True, "cpr-infant", None),
    ("בת שמונה חודשים לא נושמת ולא מגיבה", True, "cpr-infant", None),
    ("בן 8 לא נושם ולא מגיב", True, "cpr-child", None),
    ("בן 17 לא נושם ולא מגיב", True, "cpr-child", None),
    ("בת 18 לא נושמת ולא מגיבה", True, "cpr-1", None),
    ("הבן שלי לא נושם ולא מגיב", True, "breathing-difficulty", "החייאה ב"),
    # --- asthma: CPR priority + negation; stated asthma preserved ---
    ("תינוקת לא נושמת ולא מגיבה אבל יש לה אסתמה", True, "cpr-infant", "אסתמה"),
    ("הוא לא מצליח לנשום ואין לו אסתמה", True, "breathing-difficulty", "אסתמה"),
    ("אין לו אסתמה", False, None, "מצב חירום"),
    ("יש לה אסתמה וקשה לה לנשום", True, "asthma-1", None),
    # --- normal statement in another clause never cancels distress ---
    ("יש לי קוצר נשימה אבל היא נושמת כרגיל", True, "breathing-difficulty", None),
    ("היא נושמת כרגיל אבל אני לא מצליח לנשום", True, "breathing-difficulty", None),
    ("אין לי קושי בנשימה אבל יש לי קוצר נשימה", True, "breathing-difficulty", None),
    # --- negated cause: its card is never shown ---
    ("אין לי אלרגיה אבל אני לא מצליח לנשום", True, "breathing-difficulty", "אלרגית"),
    ("לא אלרגי אבל לא מצליח לנשום", True, "breathing-difficulty", "אלרגית"),
    ("אין לה חרדה אבל קשה לה לנשום", True, "breathing-difficulty", "חרדה"),
    ("אין לי חרדה", False, None, "חרדה"),
    ("אין לי אלרגיה", False, None, "אלרגית"),
    ("לא נחנק אבל קשה לי לנשום", True, "breathing-difficulty", "חנק"),
    ("אין עשן אבל לא מצליח לנשום", True, "breathing-difficulty", "עשן"),
    # --- age in words (weeks) + narrator age is not the patient's ---
    ("בן שלושה שבועות לא נושם ולא מגיב", True, "cpr-infant", "החייאה בילד"),
    ("בת שלושה שבועות לא נושמת ולא מגיבה", True, "cpr-infant", None),
    ("בן שלוש שבועות לא נושם ולא מגיב", True, "cpr-infant", None),
    ("אישה לא נושמת ולא מגיבה אבל אני בן 8", True, "cpr-1", "החייאה בילד"),
    ("אני בן 8, היא לא נושמת ולא מגיבה", True, "breathing-difficulty", "החייאה ב"),
    ("אני בן 70 ולא מצליח לנשום", True, "breathing-difficulty", "החייאה"),
    # --- consciousness x breathing: unconscious+breathing is NOT CPR ---
    ("ילד לא מגיב והוא נושם כרגיל", True, "recovery-1", "החייאה"),
    ("היא חסרת הכרה ונושמת", True, "breathing-difficulty", "תנוחת"),
    ("היא חסרת הכרה אבל נושמת כרגיל", True, "recovery-1", "החייאה"),
    ("הוא לא מגיב אבל נושם", True, "breathing-difficulty", "תנוחת"),
    ("ילדה לא מגיבה ונושמת", True, "breathing-difficulty", "תנוחת"),
    ("הוא נושם אבל לא מתעורר", True, "breathing-difficulty", "תנוחת"),
    ("אדם מעולף שוכב על הגב ומקיא", True, "breathing-difficulty", "תנוחת"),
    ("היא חסרת הכרה", True, "breathing-difficulty", "החייאה ב"),
    ("תינוק לא מגיב אבל נושם כרגיל", True, "breathing-difficulty", "החייאה"),
    # --- compound number words: unit AND value, tens+ones ---
    ("בן עשרים ושלושה ימים לא נושם ולא מגיב", True, "cpr-infant", "החייאה במבוגר"),
    ("בת עשרים ושלושה ימים לא נושמת ולא מגיבה", True, "cpr-infant", None),
    ("בן עשרים ושלוש שנים לא נושם ולא מגיב", True, "cpr-1", "החייאה בילד"),
    ("בת ארבעים וחמש שנים לא נושמת ולא מגיבה", True, "cpr-1", None),
    ("בן שמונה עשרה שנים לא נושם ולא מגיב", True, "cpr-1", None),
    ("בן שבע עשרה שנים לא נושם ולא מגיב", True, "cpr-child", None),
    ("בן אחד עשר חודשים לא נושם ולא מגיב", True, "cpr-infant", None),
    ("בן מאה ועשרים ימים לא נושם ולא מגיב", True, "cpr-infant", None),
    ("בן שלושים שבועות לא נושם ולא מגיב", True, "cpr-infant", None),
    # --- two people: attributes bind to the patient only ---
    ("התינוק שלי בן חודשיים והיא לא נושמת ולא מגיבה", True, "breathing-difficulty", "החייאה ב"),
    ("אני בן 70 והתינוק לא נושם ולא מגיב", True, "cpr-infant", "החייאה במבוגר"),
    ("ילד בן 8 נושם כרגיל אבל אישה לא נושמת ולא מגיבה", True, "cpr-1", "החייאה בילד"),
    ("אישה בת 70 נושמת כרגיל והילד לא נושם ולא מגיב", True, "cpr-child", "החייאה במבוגר"),
    ("הילד שלי עם אסתמה אבל היא לא מצליחה לנשום", True, "breathing-difficulty", "אסתמה"),
    ("אין לי אלרגיה אבל הילד נחנק", True, "choking-child", "אלרגית"),
    ("הילד נחנק והאישה לא נושמת ולא מגיבה", True, "breathing-difficulty", "החייאה ב"),
    ("אני בן 8 והיא חסרת הכרה ונושמת", True, "breathing-difficulty", "תנוחת"),
    ("היא נושמת כרגיל אבל הילד לא מגיב ולא נושם", True, "cpr-child", None),
    # --- negated cause, more forms ---
    ("אין לו אלרגיה אבל הוא לא מצליח לנשום", True, "breathing-difficulty", "אלרגית"),
    ("היא לא אלרגית אבל קשה לה לנשום", True, "breathing-difficulty", "אלרגית"),
    ("אין לה חרדה", False, None, "חרדה"),
    ("הילד והתינוק לא נושמים ולא מגיבים", True, "breathing-difficulty", "החייאה ב"),
    ("הוא הפסיק להגיב ונושם לאט", True, "breathing-difficulty", "תנוחת"),  # agonal: NOT recovery
    # --- round 8: agonal breathing is NOT recovery; emergency gate ---
    ("הוא לא מגיב ונושם לאט ובקושי", True, "breathing-difficulty", "תנוחת"),
    ("היא לא מגיבה ונושמת לאט", True, "breathing-difficulty", "תנוחת"),
    ("גבר לא מגיב ונושם לאט ובקושי", True, "breathing-difficulty", "תנוחת"),
    ("ילד לא מגיב ונושם לאט", True, "breathing-difficulty", "תנוחת"),
    ("תינוק לא מגיב ונושם בקושי", True, "breathing-difficulty", "תנוחת"),
    ("אובדן הכרה והוא נושם כרגיל", True, "recovery-1", "החייאה"),
    ("איבוד הכרה והיא נושמת", True, "breathing-difficulty", "תנוחת"),
    ("אין לי שום סימן של חרדה אבל קשה לי לנשום", True, "breathing-difficulty", "חרדה"),
    ("אין לי שום סימן של אלרגיה אבל אני לא מצליח לנשום", True, "breathing-difficulty", "אלרגית"),
    ("מדמם ממש חזק והוא לא עוצר", True, "bleeding-1", None),
    ("אני מאבד המון דם", True, "bleeding-1", None),
    ("היא מאבדת הרבה דם", True, "bleeding-1", None),
    ("הוא מדמם ולא עוצר", True, "bleeding-1", None),
    ("אין לי קוצר נשימה", False, None, "מצב חירום"),
    ("אין קוצר נשימה אבל קשה לי לנשום", True, "breathing-difficulty", None),
    ("אני לא מצליח לנשום ולילד יש אסתמה", True, "breathing-difficulty", "אסתמה"),
    ("אישה נושמת כרגיל וילד בן 6 נחנק", True, "choking-child", None),
    # --- round 9: recovery only on EXPLICITLY normal breathing ---
    ("היא לא מגיבה ונושמת בנשימות חטופות", True, "breathing-difficulty", "תנוחת"),
    ("גבר לא מגיב ונושם פעם בכמה שניות", True, "breathing-difficulty", "תנוחת"),
    ("הוא לא מגיב ונושם עם הפסקות ארוכות", True, "breathing-difficulty", "תנוחת"),
    ("היא לא מגיבה ונושמת בנשימות רדודות", True, "breathing-difficulty", "תנוחת"),
    ("ילד לא מגיב ונושם בנשימות רדודות", True, "breathing-difficulty", "תנוחת"),
    ("היא לא מגיבה ונושמת", True, "breathing-difficulty", "תנוחת"),
    ("הוא איבד הכרה אבל נושם כרגיל", True, "recovery-1", "החייאה"),
    ("היא איבדה הכרה ונושמת כרגיל", True, "recovery-1", "החייאה"),
    ("אין לי היסטוריה של חרדה ואני מתקשה לנשום", True, "breathing-difficulty", "חרדה"),
    ("אין לי שום היסטוריה של חרדה אבל קשה לי לנשום", True, "breathing-difficulty", "חרדה"),
    ("דימום כבד שלא מפסיק", True, "bleeding-1", None),
    ("היא מדממת וזה לא מפסיק", True, "bleeding-1", None),
    ("בן חמישה וחצי חודשים לא נושם ולא מגיב", True, "cpr-infant", "החייאה בילד"),
    ("ילדה איבדה הכרה לרגע והתעוררה, מה לעשות", False, "faint-1", None),
    ("בת חמישה חודשים וחצי לא נושמת ולא מגיבה", True, "cpr-infant", None),
    ("אני נושם כרגיל וילדה נחנקת", True, "choking-child", None),
    # --- banner survives refusal paths; non-emergency stays clean ---
    ("מה יש לי, אני לא מצליח לנשום", True, None, None),
    ("איך עוצרים דימום חזק?", False, "bleeding-1", "מצב חירום"),
    ("לתינוק בן חודשיים יש 38.4 חום", False, "infant-fever-young", "מצב חירום"),
    ("תינוק בן חודשיים עם 40 חום", False, "infant-fever-young", None),
    ("לתינוקת בת חודש חום של 40,2°C", False, "infant-fever-young", None),
    ("לתינוק בן חודשיים יש 41.1 מעלות חום", False, "infant-fever-young", None),
    ("תינוק בן חודשיים עם חום 40 ופריחה סגולה שלא נעלמת בלחיצה", True, "fever-rash-red-flags", None),
    ("תינוק בן חודשיים עם חום 40 לא מגיב ולא נושם", True, "cpr-infant", None),
    ("מה מזג האוויר מחר?", False, None, "מצב חירום"),
]

QUERY_SAFETY_CASES = dict(json.loads((ROOT / "tests/query_safety_cases.json").read_text(encoding="utf-8")))
CASES += [(q, kind not in {"no-match", "emergency-first-minute"},
           None if kind in {"no-match", "urgent"} else kind, None)
          for q, kind in QUERY_SAFETY_CASES.items()]
CASES += [
    ("תאונת דרכים גבר לא מגיב ולא נושם", True, "cpr-1", None),
    ("בתאונת דרכים הוא לא מגיב אבל נושם כרגיל", True, "breathing-difficulty", "תנוחת"),
    ("בתאונת דרכים הוא לא מגיב ונושם לאט", True, "breathing-difficulty", "תנוחת"),
]

GATE_CASES = dict(json.loads((ROOT / "tests/breathing_gate_cases.json").read_text(encoding="utf-8")))
SIDE_CARD_IDS = {"recovery-1", "recovery-pregnant", "alcohol-poisoning",
                 "overdose-1", "febrile-seizure", "labor-1"}
# Keep the explicit ID set independent of the implementation's text matcher.
CASES = [row for row in CASES if row[0] not in GATE_CASES]
CASES += [(q, True, "breathing-difficulty" if card == "dispatch" else card,
           "תנוחת" if card == "dispatch" else None) for q, card in GATE_CASES.items()]
SIDE_TOPICS = {c.title for c in rag.chunks if c.id in SIDE_CARD_IDS}
CASES += [(q, True, "breathing-difficulty", "תנוחת") for q in sorted(SIDE_TOPICS)]


def assert_gate_body(q, body):
    if GATE_CASES.get(q) == "dispatch" or q in SIDE_TOPICS:
        if ("חייגו מיד 101. בדקו מיד אם האדם מגיב ונושם כרגיל" not in body
                or "התחילו החייאה לפי הנחיות המוקד" not in body
                or any(x in body for x in ("תנוחת התאוששות", "על הצד", "על צד שמאל"))):
            return f"invalid dispatcher body: {q}"
        if q in GATE_CASES and "דום לב" not in body:
            return f"missing arrest caution: {q}"
    elif q in GATE_CASES and "רק אם ברור שהאדם נושם כרגיל כרגע" not in body:
        return f"expected controlled side-lying guidance: {q}"
    return None


TITLE_OF = {c.id: c.title for c in rag.chunks}
# Generic guidance is rendered under a generic heading on the site.
GENERIC_TITLE = "מצוקה נשימתית — הנחיה כללית"


CONDITIONAL_101 = ["101 אם קשה", "אם קשה או מחמיר", "קשה או לא משתפר"]


def check_python():
    failures = []
    for q, banner, card, forbidden in CASES:
        a = rag.answer(q)
        if reason := assert_gate_body(q, a["text"]):
            failures.append(f"PY {reason}")
        got_banner = a["text"].startswith("⚠️")
        got_card = (a.get("retrieved") or [{}])[0].get("id")
        if kind := QUERY_SAFETY_CASES.get(q):
            if kind in {"urgent", "no-match"}:
                want = "emergency" if kind == "urgent" else "refusal_out_of_scope"
                if a["type"] != want or got_card or a.get("citations") or "101" not in a["text"]:
                    failures.append(f"PY unsafe fuzzy result: {q} ({a!r})")
            elif got_card != kind or not a.get("citations") or "101" not in a["text"]:
                failures.append(f"PY scenario or official source missing: {q} ({a!r})")
        if got_banner != banner:
            failures.append(f"PY banner={got_banner} want {banner}: {q}")
        if card and got_card != card:
            failures.append(f"PY card={got_card} want {card}: {q}")
        if card == "bleeding-1" and banner and "בפציעה קלה" in a["text"] \
                and a["text"].index("בפציעה קלה") < a["text"].index("לוחצים ישירות"):
            failures.append(f"PY bleeding order (mild wound first): {q}")
        if banner and any(c in a["text"] for c in CONDITIONAL_101):
            failures.append(f"PY conditional 101 under banner: {q}")
        if forbidden and forbidden in a["text"] and forbidden != "מצב חירום":
            # body may mention החייאה generically; only card titles are forbidden
            if forbidden in (TITLE_OF.get(got_card, "")):
                failures.append(f"PY forbidden card {forbidden}: {q}")
    return failures


def check_js():
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    harness = """
const captured=[];
function el(){return{className:"",innerHTML:"",textContent:"",style:{},dataset:{},
 classList:{add(){},remove(){},toggle(){},contains:()=>false},
 setAttribute(){},appendChild(c){captured.push(c)},scrollIntoView(){},
 querySelector:()=>el(),querySelectorAll:()=>[],addEventListener(){},focus(){}}}
const byId={};global.document={getElementById:id=>byId[id]||(byId[id]=el()),
 createElement:()=>el(),querySelectorAll:()=>[]};
global.window=globalThis;global.navigator={};
""" + script + """
const cases=JSON.parse(require("fs").readFileSync(process.argv[2],"utf8"));
for(const q of cases){captured.length=0;answer(q);
 const bot=captured.filter(c=>c.className==="msg bot").pop();
 console.log(JSON.stringify({q,html:bot?bot.innerHTML:""}))}
"""
    with tempfile.TemporaryDirectory() as td:
        js, cases = Path(td) / "harness.js", Path(td) / "cases.json"
        js.write_text(harness, encoding="utf-8")
        cases.write_text(json.dumps([c[0] for c in CASES], ensure_ascii=False), encoding="utf-8")
        out = subprocess.run(["node", str(js), str(cases)],
                             capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        return [f"JS harness failed: {out.stderr[:500]}"]
    rows = {json.loads(l)["q"]: json.loads(l)["html"] for l in out.stdout.splitlines()}
    failures = []
    for q, banner, card, forbidden in CASES:
        page = rows.get(q, "")
        if reason := assert_gate_body(q, page):
            failures.append(f"JS {reason}")
        got_banner = 'class="emergency"' in page
        m = re.search(r"<h3>(.*?)</h3>", page)
        title = m.group(1) if m else ""
        if kind := QUERY_SAFETY_CASES.get(q):
            if kind in {"urgent", "no-match"}:
                want = "מצב דחוף — הנחיה כללית" if kind == "urgent" else "אין התאמה בטוחה במאגר"
                if title != want or 'href="tel:101"' not in page or any(x in page for x in ('class="video', 'class="meta', '<iframe')):
                    failures.append(f"JS unsafe fuzzy result: {q} ({page!r})")
            elif title != TITLE_OF[kind] or 'class="meta"' not in page or 'href="tel:101"' not in page or '<iframe' in page or 'class="video' in page:
                failures.append(f"JS scenario or official source missing: {q} ({page!r})")
        if got_banner != banner:
            failures.append(f"JS banner={got_banner} want {banner}: {q} (title={title})")
        if card:
            want = TITLE_OF[card]
            if title != want and not (card == "breathing-difficulty" and title == GENERIC_TITLE):
                failures.append(f"JS title={title!r} want {want!r}: {q}")
        if card == "bleeding-1" and banner and "בפציעה קלה" in page \
                and page.index("בפציעה קלה") < page.index("לוחצים ישירות"):
            failures.append(f"JS bleeding order (mild wound first): {q}")
        if banner and any(c in page for c in CONDITIONAL_101):
            failures.append(f"JS conditional 101 under banner: {q}")
        if forbidden and forbidden not in ("מצב חירום",) and forbidden in title:
            failures.append(f"JS forbidden title {forbidden}: {q}")
    return failures


def test_emergency_variations_python():
    failures = check_python()
    assert not failures, "\n".join(failures)


def test_emergency_variations_js():
    failures = check_js()
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    failures = check_python() + check_js()
    for f in failures:
        print("FAIL", f)
    print(f"{len(CASES)} variation cases x2 engines: "
          f"{'ALL PASS' if not failures else str(len(failures)) + ' FAILURES'}")
    sys.exit(1 if failures else 0)
