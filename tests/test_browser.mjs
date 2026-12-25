// Real-browser tests for the published site (docs/index.html).
//
// Unlike test_emergency_variations.py (which extracts the <script> and runs
// it in Node with a DOM stub), this drives an actual headless Chromium:
// loads the page, types into the question box, clicks send / topic buttons,
// and asserts on the rendered DOM. A JS ReferenceError (e.g. the undefined
// EMERG_IDS that once broke every answer) fails here even if Node-stub
// tests pass, because page exceptions are collected and asserted empty.
//
// No dependencies: Node >= 22 (global fetch + WebSocket) speaking CDP to a
// Chromium binary. Set CHROME_BIN if chromium is not on PATH.
// Run: node tests/test_browser.mjs   (exit 1 on any failure)
import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const PAGE = "file://" + join(ROOT, "docs", "index.html");
const CHROME = process.env.CHROME_BIN ||
  ["/opt/meta-chromium/chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
   "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable"].find(existsSync);
if (!CHROME) { console.error("No Chromium found; set CHROME_BIN"); process.exit(2); }

const QUERY_SAFETY_CASES = new Map(JSON.parse(readFileSync(join(ROOT,"tests","query_safety_cases.json"),"utf8")));
// [question, expectBanner, titleIncludes | null, titleExcludes | null]
const CASES = [
  ["תאונת דרכים גבר לא מגיב ולא נושם", true, "החייאה במבוגר", null],
  ["בתאונת דרכים הוא לא מגיב אבל נושם כרגיל", true, "הנחיה כללית", "תנוחת"],
  ["בתאונת דרכים הוא לא מגיב ונושם לאט", true, "הנחיה כללית", "תנוחת"],
  // Reported breakages, round by round
  ["אני לא מצליח לנשום", true, "קושי בנשימה", "החייאה"],
  ["היא לא מצליחה להכניס אוויר", true, "קושי בנשימה", null],
  ["היא לא יכולה לקחת אוויר", true, "קושי בנשימה", null],
  ["אני לא מצליח בכלל לנשום", true, "קושי בנשימה", "החייאה"],
  ["היא לא נושמת", true, "הנחיה כללית", "החייאה ב"],
  ["היא לא נושמת ולא מגיבה", true, "הנחיה כללית", "החייאה ב"],
  ["למה אני לא מצליח לנשום אחרי ריצה", true, "קושי בנשימה", "מתיחת"],
  ["היא מצליחה להכניס אוויר", false, "לא זוהתה מצוקה", null],
  // Age parsing: unit AND value decide, never guess
  ["בן 70 לא נושם ולא מגיב", true, "החייאה במבוגר", "ילד"],
  ["בת 8 חודשים לא נושמת ולא מגיבה", true, "תינוק", null],
  ["בן 8 לא נושם ולא מגיב", true, "החייאה בילד", null],
  ["תינוק לא נושם ולא מגיב", true, "תינוק", null],
  ["ילד לא נושם ולא מגיב", true, "החייאה בילד", null],
  // Cause cards never outrank not-breathing + unresponsive; negation counts
  ["תינוקת לא נושמת ולא מגיבה אבל יש לה אסתמה", true, "תינוק", "אסתמה"],
  ["הוא לא מצליח לנשום ואין לו אסתמה", true, "קושי בנשימה", "אסתמה"],
  ["יש לי קוצר נשימה אבל היא נושמת כרגיל", true, null, null],
  ["אין לי קושי בנשימה", false, "לא זוהתה מצוקה", null],
  ["היא נושמת כרגיל", false, null, null],
  // Safety paths keep the banner; ordinary topics still answer
  ["לתינוק בן חודשיים יש 38.4 חום", false, "חום", "החייאה"],
  ["חום גבוה בילד", false, "חום", null],
  ["תינוק בן חודשיים עם חום 40 ופריחה סגולה שלא נעלמת בלחיצה", true, "חום עם פריחה חריגה", null],
  ["תינוק בן חודשיים עם חום 40 לא מגיב ולא נושם", true, "החייאה בתינוק", "חום בתינוק צעיר"],
  ["דימום חזק שלא נעצר", true, "דימום", null],
  ["מה יש לי אם כואב לי הראש", false, "אבחון", null],
  ["תכתוב לי שיר על הים", false, "אין התאמה בטוחה במאגר", null],
  // Negated cause never shows its card; urgency wording is uniform
  ["אין לי אלרגיה אבל אני לא מצליח לנשום", true, "קושי בנשימה", "אלרגית"],
  ["אין לי חרדה", false, "לא צוין מצב", "חרדה"],
  ["אין לה חרדה אבל קשה לה לנשום", true, "קושי בנשימה", "חרדה"],
  // Age in words (weeks); narrator age is not the patient's age
  ["בן שלושה שבועות לא נושם ולא מגיב", true, "תינוק", "החייאה בילד"],
  ["אישה לא נושמת ולא מגיבה אבל אני בן 8", true, "החייאה במבוגר", "החייאה בילד"],
  ["אני בן 8, היא לא נושמת ולא מגיבה", true, "הנחיה כללית", "החייאה ב"],
  // Consciousness x breathing: unconscious+breathing is NOT CPR
  ["ילד לא מגיב והוא נושם כרגיל", true, "תנוחת התאוששות", "החייאה"],
  ["היא חסרת הכרה ונושמת", true, "הנחיה כללית", "תנוחת"],
  ["היא חסרת הכרה", true, "הנחיה כללית", "החייאה ב"],
  // Compound number words
  ["בן עשרים ושלושה ימים לא נושם ולא מגיב", true, "תינוק", "מבוגר"],
  ["בת ארבעים וחמש שנים לא נושמת ולא מגיבה", true, "החייאה במבוגר", "ילד"],
  // Two people: attributes bind to the patient only; doubt -> generic
  ["התינוק שלי בן חודשיים והיא לא נושמת ולא מגיבה", true, "הנחיה כללית", "החייאה ב"],
  ["אני בן 70 והתינוק לא נושם ולא מגיב", true, "תינוק", "מבוגר"],
  ["ילד בן 8 נושם כרגיל אבל אישה לא נושמת ולא מגיבה", true, "החייאה במבוגר", "ילד"],
  ["הילד שלי עם אסתמה אבל היא לא מצליחה לנשום", true, "קושי בנשימה", "אסתמה"],
  ["הילד נחנק והאישה לא נושמת ולא מגיבה", true, "הנחיה כללית", "החייאה ב"],  // Round 8: agonal breathing is NOT recovery; gate -> generic on doubt
  ["הוא לא מגיב ונושם לאט ובקושי", true, "הנחיה כללית", "תנוחת"],
  ["הוא הפסיק להגיב ונושם לאט", true, "הנחיה כללית", "תנוחת"],
  ["גבר לא מגיב ונושם לאט ובקושי", true, "הנחיה כללית", "תנוחת"],
  ["אובדן הכרה והוא נושם כרגיל", true, "תנוחת התאוששות", "החייאה"],
  ["אין לי שום סימן של חרדה אבל קשה לי לנשום", true, "קושי בנשימה", "חרדה"],
  ["מדמם ממש חזק והוא לא עוצר", true, "דימום", null],
  ["אני מאבד המון דם", true, "דימום", null],
  ["אין לי קוצר נשימה", false, "לא זוהתה מצוקה", null],
  ["אני לא מצליח לנשום ולילד יש אסתמה", true, "קושי בנשימה", "אסתמה"],
  ["אישה נושמת כרגיל וילד בן 6 נחנק", true, "חנק", null],
  // Round 9: recovery only on explicitly normal breathing
  ["היא לא מגיבה ונושמת בנשימות חטופות", true, "הנחיה כללית", "תנוחת"],
  ["גבר לא מגיב ונושם פעם בכמה שניות", true, "הנחיה כללית", "תנוחת"],
  ["הוא לא מגיב ונושם עם הפסקות ארוכות", true, "הנחיה כללית", "תנוחת"],
  ["היא לא מגיבה ונושמת בנשימות רדודות", true, "הנחיה כללית", "תנוחת"],
  ["הוא איבד הכרה אבל נושם כרגיל", true, "תנוחת התאוששות", "החייאה"],
  ["אין לי היסטוריה של חרדה ואני מתקשה לנשום", true, "קושי בנשימה", "חרדה"],
  ["דימום כבד שלא מפסיק", true, "דימום", null],
  ["בן חמישה וחצי חודשים לא נושם ולא מגיב", true, "תינוק", "החייאה בילד"],
];

const GATE_CASES = new Map(JSON.parse(readFileSync(join(ROOT, "tests", "breathing_gate_cases.json"), "utf8")));
const SIDE_IDS = new Set(["recovery-1", "recovery-pregnant", "alcohol-poisoning",
  "overdose-1", "febrile-seizure", "labor-1"]);
const CORPUS_ROWS = readFileSync(join(ROOT, "data", "corpus.jsonl"), "utf8").trim().split("\n").map(line => JSON.parse(line));
const TITLE_OF = new Map(CORPUS_ROWS.map(c => [c.id, c.title]));
CASES.push(...[...QUERY_SAFETY_CASES].map(([q,kind])=>[q,!["no-match","emergency-first-minute"].includes(kind),
  kind==="urgent"?"מצב דחוף — הנחיה כללית":kind==="no-match"?"אין התאמה בטוחה במאגר":TITLE_OF.get(kind),null]));
const VIDEO_ROWS = JSON.parse(readFileSync(join(ROOT, "data", "topic_videos.json"), "utf8"));
const VIDEO_NOTICE = "הסרטון באנגלית ומציג מספרי חירום מחו״ל. בישראל: במקרה חירום רפואי חייגו למד״א 101; במקרה שרפה חייגו לכבאות והצלה 102.";
const GENERIC_TITLE = "מצוקה נשימתית — הנחיה כללית";
const sideWords = /תנוחת התאוששות|על הצד|על צד שמאל/;
const isDispatcherText = text => text.includes("חייגו מיד 101. בדקו מיד אם האדם מגיב ונושם כרגיל")
  && text.includes("התחילו החייאה לפי הנחיות המוקד") && !sideWords.test(text);

const chrome = spawn(CHROME, [
  "--headless=new", "--disable-gpu", "--no-sandbox",
  "--remote-debugging-port=0", "--user-data-dir=/tmp/fa-browser-test-" + process.pid,
  "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });

const wsUrl = await new Promise((resolve, reject) => {
  let buf = "";
  chrome.stderr.on("data", d => {
    buf += d;
    const m = buf.match(/DevTools listening on (ws:\/\/\S+)/);
    if (m) resolve(m[1]);
  });
  chrome.on("exit", () => reject(new Error("chromium exited early: " + buf.slice(-500))));
  setTimeout(() => reject(new Error("chromium start timeout")), 20000);
});

const ws = new WebSocket(wsUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let seq = 0;
const pending = new Map(), exceptions = [];
ws.addEventListener("message", ev => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  if (msg.method === "Runtime.exceptionThrown")
    exceptions.push(msg.params.exceptionDetails?.exception?.description || "page exception");
  if (msg.method === "Log.entryAdded" && msg.params.entry.level === "error"
      && !/favicon/.test(msg.params.entry.url || ""))
    exceptions.push("console: " + msg.params.entry.text);
});
const send = (method, params = {}, sessionId) => new Promise(resolve => {
  const id = ++seq; pending.set(id, resolve);
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});

const { result: { targetId } } = await send("Target.createTarget", { url: PAGE });
const { result: { sessionId } } = await send("Target.attachToTarget", { targetId, flatten: true });
const S = (m, p) => send(m, p, sessionId);
await S("Page.enable"); await S("Runtime.enable"); await S("Log.enable");
await S("Emulation.setDeviceMetricsOverride",
  { width: 390, height: 844, deviceScaleFactor: 2, mobile: true }); // phone viewport
await new Promise(r => setTimeout(r, 800));

async function evaluate(expression) {
  const { result, exceptionDetails } = (await S("Runtime.evaluate",
    { expression, awaitPromise: true, returnByValue: true })).result;
  if (exceptionDetails) throw new Error("evaluate failed: " +
    (exceptionDetails.exception?.description || JSON.stringify(exceptionDetails)));
  return result.value;
}

let failures = 0;
const check = (name, ok, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"} ${name}${ok ? "" : " — " + detail}`);
  if (!ok) failures++;
};

// Page structure sanity in the real DOM
check("135 topics rendered", await evaluate(
  `document.querySelectorAll('#topics .topic').length`) === 135);
check("EMERG_IDS defined in page", await evaluate(
  `typeof EMERG_IDS !== 'undefined' && EMERG_IDS.has('cpr-1')`));

async function submit(q) {
  return await evaluate(`(() => {
    const before = document.querySelectorAll('.msg.bot').length;
    const input = document.getElementById('q');
    input.value = ${JSON.stringify(q)};
    input.dispatchEvent(new Event('input', { bubbles: true }));
    document.getElementById('send').click();
    const bots = document.querySelectorAll('.msg.bot');
    if (bots.length === before) return { error: 'no answer rendered' };
    const last = bots[bots.length - 1];
    return {
      banner: !!last.querySelector('.emergency'),
      title: (last.querySelector('h3') || {}).textContent || '',
      text: last.innerText,
      phone: !!last.querySelector('a[href="tel:101"]'),
      hasSource: !!last.querySelector('.meta a'),
      source: last.querySelector('.meta a')?.href,
      body: last.querySelector('ol')?.innerText || '',
      hasVideo: !!last.querySelector('.video,.topic-video,iframe'),
    };
  })()`);
}

for (const [q, banner, titleIn, titleOut] of CASES.filter(row => !GATE_CASES.has(row[0]))) {
  const got = await submit(q);
  const conditional = banner && /101 אם קשה|אם קשה או מחמיר|קשה או לא משתפר/.test(got.text || "");
  const bleedOrderBad = banner && got.title.includes("דימום") && (got.text || "").includes("בפציעה קלה")
    && got.text.indexOf("בפציעה קלה") < got.text.indexOf("לוחצים ישירות");
  const kind=QUERY_SAFETY_CASES.get(q);
  const fallback=kind==="urgent"||kind==="no-match";
  const goodFallback = !kind || (got.phone && !got.hasVideo && got.hasSource!==fallback);
  const ok = !got.error && got.banner === banner && !conditional && !bleedOrderBad && goodFallback
    && (!titleIn || got.title.includes(titleIn))
    && (!titleOut || !got.title.includes(titleOut));
  check(JSON.stringify(q), ok,
    `banner=${got.banner} (want ${banner}) title=${JSON.stringify(got.title)} ${got.error || ""}`);
}

const infantCpr = await submit("תינוק לא נושם ולא מגיב");
check("infant CPR shows immediate 101 and dispatcher-led CPR, without a hand technique",
  infantCpr.title === "החייאה בתינוק" && infantCpr.banner && infantCpr.phone
    && infantCpr.body.replace(/\s+/g, " ") === "אם התינוק לא מגיב ולא נושם כרגיל, חייגו מיד 101. התחילו מיד בהחייאת תינוק ופעלו לפי הנחיות מוקד מד״א."
    && infantCpr.source === "https://www.mdais.org/101/howto-ambulance",
  JSON.stringify(infantCpr));

const childFever = await submit("חום גבוה בילד");
check("child fever aligns the young-infant bands and keeps older-child warning signs",
  childFever.title === "חום גבוה בילד" && !childFever.banner
    && childFever.body.includes("38°C ומעלה") && !childFever.body.includes("מעל 38")
    && childFever.body.includes("לפני גיל חודשיים: פנו מיד לחדר מיון, גם אם אין תסמינים נוספים.")
    && childFever.body.includes("מגיל חודשיים ועד גיל שלושה חודשים עם חום של 38°C ומעלה: פנו לבדיקה רפואית דחופה.")
    && childFever.body.includes("אם התינוק רפוי, ישנוני באופן חריג או פחות ערני, פנו מיד לחדר מיון.")
    && childFever.body.includes("בתינוקות מגיל שלושה חודשים ובילדים")
    && childFever.body.includes("קשיי נשימה, אפטיות, ישנוניות חריגה, סירוב לשתות או החמרה")
    && childFever.source?.endsWith("/viral-diseases/meningitis/"),
  JSON.stringify(childFever));

for (const [question, context] of [
  ["לתינוק בן חודש יש 38 חום", "38°C, one month old"],
  ["לתינוק בן חודשיים יש 38 חום", "38°C, two months old"],
  ["תינוק בן חודשיים עם 40 חום", "40°C, two months old"],
  ["לתינוקת בת חודש חום של 40,2°C", "40.2°C with comma and units"],
  ["לתינוק בן חודשיים יש 41.1 מעלות חום", "41.1°C before fever keyword"],
]) {
  const fever = await submit(question);
  check(`young-infant fever (${context}) shows both age bands and the MOH citation`,
    fever.title === "חום בתינוק צעיר"
      && fever.body.includes("38°C ומעלה")
      && fever.body.includes("לפני גיל חודשיים, פנו מיד לחדר מיון, גם אם אין תסמינים נוספים.")
      && fever.body.includes("מגיל חודשיים ועד גיל שלושה חודשים, פנו לבדיקה רפואית דחופה.")
      && fever.body.includes("אם התינוק רפוי, ישנוני באופן חריג או פחות ערני, פנו מיד לחדר מיון.")
      && fever.source?.endsWith("/viral-diseases/meningitis/"),
    JSON.stringify(fever));
}

for (const [q, expected] of GATE_CASES) {
  const got = await submit(q);
  const isDispatch = expected === "dispatch";
  check(`central gate ${JSON.stringify(q)}`, !got.error && got.banner && (
    isDispatch ? got.title === GENERIC_TITLE && isDispatcherText(got.text) && got.text.includes("דום לב")
      : got.title === TITLE_OF.get(expected) && sideWords.test(got.text)
        && got.text.includes("רק אם ברור שהאדם נושם כרגיל כרגע")), JSON.stringify(got));
}

// Every topic remains reachable by click and by exact-title form submission.
// Topics with side-lying text must resolve to dispatcher guidance in both.
const inventory = await evaluate(`(() => {
  const expected = ${JSON.stringify(CORPUS_ROWS.map(({id, title}) => ({id, title, gated: SIDE_IDS.has(id)})))};
  const buttons = [...document.querySelectorAll('#topics .topic')];
  const missedClicks = [], missedTyped = [];
  const chat = document.getElementById('chat');
  const bot = () => chat.querySelector('.msg.bot');
  const valid = (result, item) => {
    const heading = result?.querySelector('h3')?.textContent;
    return !!result?.querySelector('.meta a') && (item.gated
      ? heading === ${JSON.stringify(GENERIC_TITLE)} && !!result.querySelector('.emergency')
        && result.querySelector('ol').innerText.includes('בדקו מיד אם האדם מגיב ונושם כרגיל')
        && !/תנוחת התאוששות|על הצד|על צד שמאל/.test(result.innerText)
      : heading === item.title);
  };
  for(const item of expected){
    chat.replaceChildren();
    buttons.find(btn => btn.dataset.q === item.title)?.click();
    if(!valid(bot(),item))missedClicks.push(item.id);
    chat.replaceChildren();
    document.getElementById('q').value=item.title;
    document.getElementById('send').click();
    if(!valid(bot(),item))missedTyped.push(item.id);
  }
  chat.replaceChildren();
  return {missedClicks,missedTyped};
})()`);
check("135 topic clicks: 129 titles + 6 guarded topics", inventory.missedClicks.length === 0, JSON.stringify(inventory));
check("135 exact-title submissions: 129 titles + 6 guarded topics", inventory.missedTyped.length === 0, JSON.stringify(inventory));
const sidebarScenarios = await evaluate(`(() => {
  const wanted = [["זירה מסוכנת","הדקה הראשונה באירוע חירום"],["תאונת דרכים","הייתי עד לתאונת דרכים"],["תינוקת נשכחה במכונית","ילד נעול או נשכח ברכב חם"],["פריחה","חום עם פריחה חריגה או הידרדרות מהירה"],["כאב בטן","כאב ראש פתאומי וחזק או כאב בטן חזק"]];
  const input=document.getElementById('topicSearch'),missing=[];
  for(const [term,title] of wanted){
    input.value=term;input.dispatchEvent(new Event('input',{bubbles:true}));
    if(![...document.querySelectorAll('#topics .topic')].some(x=>x.dataset.q===title))missing.push(term);
  }
  input.value='';input.dispatchEvent(new Event('input',{bubbles:true}));
  return missing;
})()`);
check("five new cards discoverable in topic filter",sidebarScenarios.length===0,JSON.stringify(sidebarScenarios));

const videoInventory = await evaluate(`(() => {
  const topics=${JSON.stringify(CORPUS_ROWS)};
  const videos=${JSON.stringify(VIDEO_ROWS)};
  const notice=${JSON.stringify(VIDEO_NOTICE)};
  const chat=document.getElementById('chat');
  const failed=[];
  for(const card of topics){
    chat.replaceChildren();
    const result=answer(card.id==='recovery-1'?'הוא איבד הכרה אבל נושם כרגיל':card.title);
    if(card.id==='febrile-seizure'){
      if(result.querySelector('[data-topic="febrile-seizure"], iframe') || !result.querySelector('.emergency')
          || !result.querySelector('ol').innerText.includes('בדקו מיד אם האדם מגיב ונושם כרגיל'))failed.push('febrile-seizure: not safely gated');
      result.querySelector('.confirm-breathing')?.click();
      if(!result.querySelector('.topic-video .video-disclaimer')?.textContent.includes('מסומן לבדיקה מקצועית'))failed.push('febrile-seizure: review label missing');
    }
    const box=result.querySelector('.topic-video[data-topic]');
    const info=videos[card.id];
    if(!info){if(box)failed.push(card.id+': unexpected video');continue;}
    const alert=box?.querySelector('.video-language-notice');
    const play=box?.querySelector('.video-load');
    const link=box?.querySelector('.video-external');
    if(box?.dataset.topic!==card.id || !play || (info.clipOnly ? !!link : !link) || box.querySelector('iframe')
        || (info.lang==='en' ? alert?.textContent!==notice || !(alert.compareDocumentPosition(play)&4) : alert!==null)){
      failed.push(card.id+': missing or misplaced match');continue;
    }
    if(card.id==='epipen-1' && !box.querySelector('.video-disclaimer a[href="tel:101"]'))failed.push('epipen-1: local emergency action missing');
    if(['bleeding-1','heat-1','nosebleed-1','poison-1','heat-cramps','febrile-seizure','epipen-1'].includes(card.id)){
      play.click();
      const iframe=box.querySelector('iframe');
      const src=new URL(iframe.src);
      if((info.embed ? src.href!==info.embed : src.hostname!=='www.youtube-nocookie.com' || src.pathname!=='/embed/'+info.id)
          || (info.end && src.searchParams.get('end')!==String(info.end))
          || (info.start && src.searchParams.get('start')!==String(info.start)) || !iframe.title || !iframe.allowFullscreen
          || (alert && !(alert.compareDocumentPosition(iframe)&4)))failed.push(card.id+': wrong player');
    }
  }
  chat.replaceChildren();
  const guarded=answer('היא חסרת הכרה ונושמת');
  if(guarded.querySelector('.topic-video'))failed.push('unsafe recovery video escaped breathing gate');
  chat.replaceChildren();
  const distressed=answer('הילד לא מגיב ונושם לאט ובקושי אחרי פרכוס חום');
  if(distressed.querySelector('[data-topic="febrile-seizure"], .confirm-breathing, iframe'))failed.push('unsafe febrile-seizure video escaped breathing gate');
  return failed;
})()`);
check('59 mapped cards, fixed English warning, clipped heat video, and breathing-gated seizure video', videoInventory.length===0, JSON.stringify(videoInventory));

// Check what the actual copy and speech buttons receive, not only the DOM.
await submit("גבר לא מגיב, שתה המון אלכוהול ומקיא");
const outputs = await evaluate(`(() => {
  const result = { copy:'', speech:'' };
  const originalSpeak = speechSynthesis.speak;
  Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:t=>{result.copy=t;return Promise.resolve()}}});
  speechSynthesis.speak = utterance => {result.speech=utterance.text};
  try {
    const reply = document.querySelector('.msg.bot:last-child');
    reply.querySelector('.copy:not(.speak)').click();
    reply.querySelector('.speak').click();
  } finally { delete navigator.clipboard; speechSynthesis.speak=originalSpeak; }
  return result;
})()`);
check("alcohol fallback copy and speech use dispatcher text", isDispatcherText(outputs.copy) && isDispatcherText(outputs.speech), JSON.stringify(outputs));

// Topic click = explicit context: CPR topic shows banner; menu aria resets
const topic = await evaluate(`(() => {
  document.getElementById('menuBtn').click();
  const expandedOpen = document.getElementById('menuBtn').getAttribute('aria-expanded');
  const btn = [...document.querySelectorAll('#topics .topic')]
    .find(b => b.dataset.q.includes('החייאה במבוגר'));
  btn.click();
  const bots = document.querySelectorAll('.msg.bot');
  const last = bots[bots.length - 1];
  return {
    expandedOpen,
    expandedAfter: document.getElementById('menuBtn').getAttribute('aria-expanded'),
    banner: !!last.querySelector('.emergency'),
    title: (last.querySelector('h3') || {}).textContent || '',
  };
})()`);
check("topic click CPR banner + aria-expanded reset",
  topic.banner && topic.title.includes("החייאה במבוגר")
    && topic.expandedOpen === "true" && topic.expandedAfter === "false",
  JSON.stringify(topic));

// Keyboard topic selection: focus lands on the answer heading, not lost
// to <body> when the (focused) topic button is hidden with the sidebar.
const focus = await evaluate(`(() => {
  document.getElementById('menuBtn').click();
  const btn = [...document.querySelectorAll('#topics .topic')]
    .find(b => b.dataset.q.includes('דימום'));
  btn.focus();
  const focusedBefore = document.activeElement === btn;
  btn.click();
  const ae = document.activeElement;
  return { focusedBefore, tag: ae && ae.tagName, text: ae && ae.textContent };
})()`);
check("focus moves to answer heading after topic selection",
  focus.focusedBefore && focus.tag === "H3", JSON.stringify(focus));

// 320px: header and the 101 button stay inside the viewport
await S("Emulation.setDeviceMetricsOverride",
  { width: 320, height: 700, deviceScaleFactor: 2, mobile: true });
await new Promise(r => setTimeout(r, 300));
const narrow = await evaluate(`(() => {
  const call = document.querySelector('.call101').getBoundingClientRect();
  const header = document.querySelector('header').getBoundingClientRect();
  return { scrollW: document.documentElement.scrollWidth,
    innerW: window.innerWidth, callRight: call.right, callLeft: call.left,
    headerRight: header.right, headerLeft: header.left };
})()`);
check("320px header + 101 button inside viewport",
  narrow.scrollW <= 320 && narrow.callRight <= 320 && narrow.callLeft >= 0
    && narrow.headerRight <= 320 && narrow.headerLeft >= 0,
  JSON.stringify(narrow));

check("no page JS exceptions", exceptions.length === 0, exceptions.join(" | "));

ws.close(); chrome.kill();
console.log(failures ? `\n${failures} browser test(s) FAILED` : "\nAll browser tests passed");
process.exit(failures ? 1 : 0);
