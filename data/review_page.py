#!/usr/bin/env python3
"""Review page: one HTML page with every data-curation question that needs a human look.

Each card = one question, with a YouTube link that jumps to the right second, pictures
where they help (names), and answer buttons. Answers are kept in the browser while you
work and saved with the "Download answers" button as review_answers.csv, which a script
then applies to the data.

Sections:
  A  Names         labels that are not a person ("DAILY MOTH"), generic roles ("Woman"),
                   several-people labels. Unknown faces are shown next to recurring people.
  C  Suspicious    units that fail a check: does the person start/stop signing about here?
  D  Disputed      both annotators have the line but disagree: which version is right?
  E  One person    videos with only one annotated signer

  python data/review_page.py --turns merged/turns_merged.csv --inventory merged/inventory.csv \
      --names signer_names.csv --videos_dir VIDEOS --out review.html
(Annotation-first since 2026-12-02: no transcript is read; the old section B "missing lines" is gone.)

--videos_dir is only needed for the pictures in section A (needs ffmpeg; see people_index.py).
"""
import argparse
import base64
import csv
import html
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEVERAL = re.compile(r"\b(and|all|both)\b|[;/&+]", re.I)
KNOWN_ANSWERS = {("lFYahVTltg0", "Woman"): "Shayna Unger"}       # given by the user, 2026-12-01
# No other suggestions are filled in (user, 2026-12-03): the reviewer types every name.


def mmss(t):
    """Seconds -> 'm:ss.s' like the YouTube player (h:mm:ss.s past one hour). 62.5 -> '1:02.5'."""
    t = float(t)
    h, rest = divmod(t, 3600)
    m, sec = divmod(rest, 60)
    return (f"{int(h)}:{int(m):02d}:{sec:04.1f}" if h else f"{int(m)}:{sec:04.1f}")


def when(t):
    """'1:02.5 (62.5 s)' for showing a time on a card."""
    return f"{mmss(t)} ({float(t):.1f} s)"


def parse_time(x):
    """'1:02.5', '1:02:15', '62.5' -> seconds (float); None if it cannot be read."""
    x = str(x or "").strip().replace(",", ".")
    if not x:
        return None
    try:
        parts = [float(p) for p in x.split(":")]
    except ValueError:
        return None
    if len(parts) > 3 or any(p < 0 for p in parts):
        return None
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return round(sec, 2)


def yt(video, t):
    return f"https://www.youtube.com/watch?v={video}&t={max(0, int(float(t)) - 2)}s"


def lines_of(u):
    a, _, b = str(u["lines"]).partition("-")
    return list(range(int(a), int(b or a) + 1))


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- questions
def name_cards(turns, names):
    """One card per (video, label) whose person id is video-specific (not a real name yet)."""
    cards = []
    for r in names:
        pid = r["person_id"]
        vids = (r.get("videos") or "").split()
        if not (len(vids) == 1 and pid.startswith(vids[0] + ":")):
            continue
        v, name = vids[0], r["name"]
        units = sorted((u for u in turns if u["video"] == v and u["signer"] == name),
                       key=lambda u: float(u["start"]) - float(u["end"]))
        if not units:
            continue
        u = units[0]
        kind = ("several" if SEVERAL.search(name) else
                "label" if "moth" in name.lower() else "generic")
        q = {"several": f'"{name}" is one label for several people. Does one of them actually sign '
                        f'these units? If yes, who? If they truly sign together, choose "several".',
             "label": f'"{name}" is the show, not a person. Which host is signing (Alex, Renca, Callie, '
                      f'someone else)?',
             "generic": f'"{name}" has no name. Is this the same face as someone in the gallery? '
                        f'If not, choose "no match".'}[kind]
        cards.append(dict(id=f"A|{v}|{name}", section="A", video=v, lines=u["lines"], kind=kind,
                          title=f"{v}: {name}", question=q, start=u["start"], end=u["end"],
                          text=u["text"], prefill=KNOWN_ANSWERS.get((v, name), ""),
                          units=len(units)))
    return cards


def new_label_cards(turns, names, answered=()):
    """Labels in the merged table that the name table does not know yet (e.g. the tool's new role
    labels "Interviewer", "NTID President"). A row covers a label if it has the same name and is either
    a real person id or this video's own id ("VID:label")."""
    covered = {(r["name"], r["person_id"]) for r in names}
    real = {r["name"] for r in names if ":" not in r["person_id"]}
    by = defaultdict(list)
    for u in turns:
        if ((u["video"], u["signer"]) in answered or not u["signer"] or u["signer"] in real
                or (u["signer"], f'{u["video"]}:{u["signer"]}') in covered):
            continue
        if True:
            by[(u["video"], u["signer"])].append(u)
    cards = []
    for (v, name), us in sorted(by.items()):
        prefill = KNOWN_ANSWERS.get((v, name), "")
        u = max(us, key=lambda u: float(u["end"]) - float(u["start"]))
        cards.append(dict(id=f"A|{v}|{name}", section="A", video=v, lines=u["lines"], kind="new",
                          title=f"{v}: {name}", start=u["start"], end=u["end"], text=u["text"],
                          prefill=prefill, units=len(us),
                          question=f'New label from the tool: "{name}". Who is this person?'))
    return cards


def pair_cards(turns):
    """Section N: in one video the tool uses one name and annotator 2 another for the same lines
    (e.g. tool "Interviewer", annotator 2 "Alex"). One answer settles every line of that pair."""
    from check_annotations import same_person
    by = defaultdict(list)
    for u in turns:
        a, t = (u.get("a2_signer") or "").strip(), (u.get("tool_signer") or "").strip()
        if a and t and not same_person(a, t) and "signer fixed in review" not in (u.get("reasons") or ""):
            by[(u["video"], t, a)].append(u)
    cards = []
    for (v, t, a), us in sorted(by.items()):
        u = max(us, key=lambda u: float(u["end"]) - float(u["start"]))
        cards.append(dict(id=f"N|{v}|{t}|{a}", section="N", video=v, lines=u["lines"], kind="pair",
                          title=f"{v}: tool \"{t}\" / annotator 2 \"{a}\" ({len(us)} lines)",
                          start=u["start"], end=u["end"], text=u["text"], units=len(us),
                          question=f'On {len(us)} line(s) the tool says "{t}" and annotator 2 says "{a}". '
                                   f'Same person? If yes, type the name to use.'))
    return cards


def unit_card(u, section, question, extra=None):
    c = dict(id=f"{section}|{u['video']}|{u['lines']}", section=section, video=u["video"], lines=u["lines"],
             title=f"{u['video']}: line {u['lines']} — {u['signer']}", question=question,
             start=u["start"], end=u["end"], text=u["text"], signer=u["signer"], words=u["words"],
             wps=u["wps"], reasons=u["reasons"])
    c.update(extra or {})
    return c


def suspicious_cards(turns):
    bad = Counter(u["video"] for u in turns if u["confidence"] == "suspicious")
    us = sorted((u for u in turns if u["confidence"] == "suspicious"),
                key=lambda u: (-bad[u["video"]], u["video"], float(u["start"])))
    return [unit_card(u, "C", f"Does {u['signer']} start signing about {when(u['start'])} and stop "
                                f"about {when(u['end'])}? ({u['words']} words, {u['wps']} words/s)")
            for u in us]


SHORT_DISPUTED_WORDS = 5     # user, 2026-12-09: disputed units this short take annotator 2's version, no card


def disputed_cards(turns):
    """Section D. Not shown: units of <= SHORT_DISPUTED_WORDS words (annotator 2 was right on 36 of 43
    checked short ones) and units of memory-only videos (user, 2026-12-09)."""
    us = [u for u in turns if u.get("plausible_kind") == "disputed" and u.get("memory_only") != "yes"
          and int(u.get("words") or 0) > SHORT_DISPUTED_WORDS]
    us.sort(key=lambda u: (u["video"], float(u["start"])))
    return [unit_card(u, "D", "The two annotators disagree. Which version is right?",
                      dict(a2=f"{mmss(u['a2_start'] or 0)}–{mmss(u['a2_end'] or 0)}, {u['a2_signer']}",
                           tool=f"{mmss(u['tool_start'] or 0)}–{mmss(u['tool_end'] or 0)}, {u['tool_signer']}",
                           a2_start=u["a2_start"] or u["start"], tool_start=u["tool_start"] or u["start"]))
            for u in us]


def tool_only_cards(turns):
    """Section F: lines only the tool has, in a video annotator 2 did (plausible_kind tool_only).
    Annotator 2 was told to leave out non-signing, so these are used only after a yes here."""
    us = sorted((u for u in turns if u.get("plausible_kind") == "tool_only"),
                key=lambda u: (u["video"], float(u["start"])))
    return [unit_card(u, "F", f"Only the tool has this. Does {u['signer']} sign it, about "
                                f"{when(u['start'])} to {when(u['end'])}?") for u in us]


def spot_check_cards(turns, videos, per_video=3):
    """Section G: a few units (start, middle, end) from videos where one source was set aside."""
    cards = []
    for v in sorted(videos):
        us = sorted((u for u in turns if u["video"] == v), key=lambda u: float(u["start"]))
        if not us:
            continue
        idx = sorted({0, len(us) // 2, len(us) - 1})[:per_video]
        cards += [unit_card(us[i], "G", f"Spot check ({v} uses one source only): does {us[i]['signer']} "
                                        f"sign this text, about {when(us[i]['start'])} to {when(us[i]['end'])}?")
                  for i in idx]
    return cards


def partial_check_cards(turns, n=5, seed=13):
    """Section G: n random tool-only lines from videos where annotator 2 skipped big parts (those lines
    get no card of their own), as a confirmation that the rule is right (user, 2026-12-03)."""
    import random
    us = sorted((u for u in turns if "he covers only" in (u.get("reasons") or "")),
                key=lambda u: (u["video"], float(u["start"])))
    pick = sorted(random.Random(seed).sample(us, min(n, len(us))), key=lambda u: (u["video"], float(u["start"])))
    return [unit_card(u, "G", f"Confirmation (annotator 2 skipped big parts of this video, so the tool's lines "
                              f"are used without a card): does {u['signer']} sign this, about {when(u['start'])} "
                              f"to {when(u['end'])}?") for u in pick]


def one_person_cards(turns):
    people = defaultdict(set)
    for u in turns:
        people[u["video"]].add(u["signer"])
    return [dict(id=f"E|{v}|-", section="E", video=v, lines="", title=f"{v}: only {sorted(p)[0]} annotated",
                 question="Only one signer is annotated in this video. Does anyone else sign? Who, and "
                          "roughly when?", start=0, end="")
            for v, p in sorted(people.items()) if len(p) == 1]


# ---------------------------------------------------------------- pictures
def pictures(cards, turns, names, videos_dir, ffmpeg_path=None):
    """Stills for section A cards and a gallery of people seen in 2+ videos."""
    import people_index as pi
    ff = pi.find_ffmpeg(ffmpeg_path)
    if not videos_dir:
        return {}, []
    if not ff:
        print("NO PICTURES: ffmpeg not found. Install it with  pip install imageio-ffmpeg  "
              "or give --ffmpeg /path/to/ffmpeg")
        return {}, []
    vids = sorted({c["video"] for c in cards if c["section"] == "A"} | {u["video"] for u in turns})
    found = sum(bool(pi.find_video(videos_dir, v)) for v in vids)
    print(f"pictures: ffmpeg = {ff}; videos found in {videos_dir}: {found} of {len(vids)}")
    if not found:
        print("NO PICTURES: no video files found there. Check the folder and that files are named "
              "after the video id (e.g. 1HLIHVfPiWE.mp4).")
        return {}, []
    pi.FFMPEG = ff
    nvid = Counter()
    for r in names:
        if ":" not in r["person_id"]:
            nvid[r["person_id"]] += len((r.get("videos") or "").split())
    recurring = sorted(p for p, n in nvid.items() if n >= 2)
    alias = defaultdict(set)
    for r in names:
        if r["person_id"] in recurring:
            alias[r["person_id"]].add(r["name"])
    shots = {}

    def grab(key, video, t):
        path = pi.find_video(videos_dir, video)
        if not path:
            return
        with tempfile.TemporaryDirectory() as tmp:
            jpg = os.path.join(tmp, "x.jpg")
            if pi.ffmpeg_grab(path, float(t), jpg):
                with open(jpg, "rb") as f:
                    shots[key] = base64.b64encode(f.read()).decode()

    for c in cards:
        if c["section"] == "A":
            grab(c["id"], c["video"], (float(c["start"]) + float(c["end"])) / 2)
    gallery = []
    for p in recurring:
        us = sorted((u for u in turns if u["signer"] in alias[p] and u["confidence"] != "suspicious"),
                    key=lambda u: float(u["start"]) - float(u["end"]))
        if us:
            u = us[0]
            grab(f"G|{p}", u["video"], (float(u["start"]) + float(u["end"])) / 2)
            gallery.append(dict(person=p, video=u["video"], key=f"G|{p}"))
    return shots, gallery


# ---------------------------------------------------------------- page
CSS = """body{font-family:system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 20px;z-index:2;
display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header h1{font-size:18px;margin:0}main{padding:16px 20px;max-width:1100px}
h2{font-size:17px;margin:28px 0 6px}.intro{font-size:13px;color:#555;margin:0 0 10px}
.card{background:#fff;border:1px solid #ddd;border-left:5px solid #d9822b;border-radius:6px;padding:12px;margin:10px 0}
.card.done{border-left-color:#3a8f4b;opacity:.75}.card h3{font-size:14px;margin:0 0 4px}
.q{font-size:14px;margin:4px 0 8px}.meta{font-size:12px;color:#555}.txt{font-size:13px;background:#fafafa;
padding:6px;border-radius:4px;margin:6px 0}.opts label{display:inline-block;margin:3px 10px 3px 0;font-size:13px}
input[type=text],input[type=number]{font-size:13px;padding:3px 5px}input.t{width:70px}.tv{font-size:12px}input.n{width:260px}
img{max-width:300px;border-radius:4px;display:block;margin:6px 0}.gal{display:flex;flex-wrap:wrap;gap:8px}
.gal figure{margin:0;width:150px;font-size:11px}.gal img{width:150px}a{color:#0b62b5}
button{font-size:14px;padding:6px 12px;cursor:pointer}table{border-collapse:collapse;font-size:13px}
td{border-top:1px solid #eee;padding:4px 6px;vertical-align:top}.prog{font-size:14px}"""

OPTIONS = {"A": [("is_person", "this person (type name below)"), ("no_match", "no match: new person"),
                 ("several", "several sign at once"), ("unsure", "unsure")],
           "C": [("ok", "ok"), ("start_off", "start off"), ("end_off", "end off"),
                          ("wrong_person", "wrong person"), ("nobody", "nobody signs"), ("unsure", "unsure")],
           "D": [("annotator2", "annotator 2 right"), ("tool", "tool right"),
                 ("both_wrong", "both wrong (give times)"), ("unsure", "unsure")],
           "E": [("only_one", "really only one"), ("others", "others sign too (note who/when)"),
                 ("unsure", "unsure")],
           "F": [("signs", "yes, signs here"), ("times_off", "signs, but times off (give times)"),
                 ("wrong_person", "wrong person"), ("nobody", "nobody signs (drop it)"), ("unsure", "unsure")],
           "N": [("same", "same person (name below)"), ("different", "different people"),
                 ("unsure", "unsure")],
           "G": [("ok", "ok"), ("wrong_text", "text does not fit the signing"), ("times_off", "times off"),
                 ("wrong_person", "wrong person"), ("unsure", "unsure")]}
INTRO = {
    "A": "Names that are not a real person yet. Compare the picture with the gallery of people who appear "
         "in several videos. You do not need to know who they are: 'no match' is a fine answer.",
    "C": "Units that failed an automatic check. Watch the hands only: does the named person start and stop "
         "signing about at these times? If not, type better times as the YouTube player shows them (m:ss). "
         "Worst videos first.",
    "D": "Both annotators have this line but disagree on time or signer. Open both links and pick the one "
         "that fits the signing.",
    "E": "Videos where only one signer is annotated.",
    "N": "The two annotators use different names on the same lines. One answer per pair: if they are the "
         "same person, all those lines stop being disputed. Open the video link to see who signs.",
    "F": "Lines only the tool has, in videos annotator 2 did. Annotator 2 was told to leave out non-signing "
         "(clips, captions on screen), so each line is used only if you say someone signs it.",
    "G": "A few units from videos where one annotator was set aside (decisions/video_decisions.csv). "
         "If these look right, the rest of the video is trusted the same way."}
TITLES = {"A": "A. Names", "C": "C. Suspicious units", "D": "D. Disputed lines (optional, do last)",
          "E": "E. One-person videos", "N": "N. Name pairs", "F": "F. Tool-only lines", "G": "G. Spot checks"}


def esc(x):
    return html.escape(str(x if x is not None else ""))


def card_html(c, shots, people):
    links = (f'<a href="{yt(c["video"], c["start"] or 0)}" target="_blank">open video '
             f'(starts ~2 s before {mmss(c["start"] or 0)})</a>')
    if c["section"] == "D":
        links = (f'<a href="{yt(c["video"], c["a2_start"])}" target="_blank">annotator 2: {esc(c["a2"])}</a> &nbsp;·&nbsp; '
                 f'<a href="{yt(c["video"], c["tool_start"])}" target="_blank">tool: {esc(c["tool"])}</a>')
    body = ""
    if c.get("text"):
        body += f'<div class="txt">{esc(c["text"])}</div>'
    if c.get("reasons"):
        body += f'<div class="meta">flagged because: {esc(c["reasons"])}</div>'
    if c["id"] in shots:
        body += f'<img src="data:image/jpeg;base64,{shots[c["id"]]}" alt="still from {esc(c["video"])}">'
    opts = "".join(f'<label><input type="radio" name="{esc(c["id"])}" value="{v}"> {esc(t)}</label>'
                   for v, t in OPTIONS[c["section"]])
    extra = ""
    if c["section"] in "AN":
        extra = (f'<input type="text" class="n" data-k="person" list="people" placeholder="person (e.g. Alex)" '
                 f'value="{esc(c.get("prefill", ""))}">')
    elif c["section"] in "CDFG":
        extra = ('better times: start <input class="t" data-k="start" placeholder="m:ss"> '
                 'end <input class="t" data-k="end" placeholder="m:ss">')
    return (f'<div class="card" data-id="{esc(c["id"])}" data-section="{c["section"]}" data-video="{esc(c["video"])}" '
            f'data-lines="{esc(c["lines"])}"><h3>{esc(c["title"])}</h3><div class="q">{esc(c["question"])}</div>'
            f'<div class="meta">{links}</div>{body}<div class="opts">{opts}</div>{extra} '
            f'<input type="text" class="n" data-k="note" placeholder="note (optional)"></div>')


JS = r"""
function secs(x){x=String(x||'').trim().replace(',','.');if(!x)return null;const p=x.split(':');
 if(p.length>3)return null;let s=0;for(const v of p){if(!/^\d+(\.\d+)?$/.test(v))return null;s=s*60+parseFloat(v)}return Math.round(s*100)/100}
function showTime(el){let o=el.nextElementSibling;if(!o||!o.classList||!o.classList.contains('tv')){o=document.createElement('span');
 o.className='tv';el.after(o)}if(!el.value){o.textContent='';return}const v=secs(el.value);
 o.textContent=v===null?' ✗ use m:ss':' = '+v+' s ';o.style.color=v===null?'#c00':'#3a8f4b'}
const KEY='review_answers_v1';let saved={};try{saved=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
function collect(card){const a={};card.querySelectorAll('input[type=radio]:checked').forEach(r=>a.answer=r.value);
 card.querySelectorAll('[data-k]').forEach(el=>{if(el.value)a[el.dataset.k]=el.value});return a}
function restore(card){const a=saved[card.dataset.id];if(!a)return;
 card.querySelectorAll('input[type=radio]').forEach(r=>{if(r.value===a.answer)r.checked=true});
 card.querySelectorAll('[data-k]').forEach(el=>{if(a[el.dataset.k]!==undefined)el.value=a[el.dataset.k]})}
function isDone(a){return !!(a.answer||a.start||a.end)}   // a filled-in suggestion alone is not an answer
function update(){let n=0,t=0;document.querySelectorAll('.card').forEach(c=>{t++;const a=collect(c);
 saved[c.dataset.id]=a;c.classList.toggle('done',isDone(a));if(isDone(a))n++});
 document.getElementById('prog').textContent=n+' of '+t+' answered';try{localStorage.setItem(KEY,JSON.stringify(saved))}catch(e){}}
document.querySelectorAll('.card').forEach(c=>{restore(c);c.addEventListener('input',e=>{if(e.target.classList.contains('t'))showTime(e.target);update()});
 c.addEventListener('change',update);c.querySelectorAll('input.t').forEach(showTime)});
update();
function q(s){s=String(s??'');return /[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s}
document.getElementById('dl').onclick=()=>{const rows=[['card_id','section','video','lines','answer','start','end','person','note','per_line']];
 document.querySelectorAll('.card').forEach(c=>{const a=collect(c);if(!isDone(a)&&!a.note)return;
  const conv=(k,v)=>/^[se]\d+$/.test(k)?(secs(v)??('?'+v)):v;
  const per=Object.keys(a).filter(k=>/^[lse]\d+$/.test(k)).map(k=>k+'='+conv(k,a[k])).join(';');
  const t=v=>v?(secs(v)??('?'+v)):'';
  rows.push([c.dataset.id,c.dataset.section,c.dataset.video,c.dataset.lines,a.answer||'',t(a.start),t(a.end),a.person||'',a.note||'',per])});
 const blob=new Blob([rows.map(r=>r.map(q).join(',')).join('\n')],{type:'text/csv'});
 const l=document.createElement('a');l.href=URL.createObjectURL(blob);l.download='review_answers.csv';l.click()};
document.getElementById('hide').onchange=e=>document.querySelectorAll('.card.done').forEach(c=>c.style.display=e.target.checked?'none':'');
"""


def build_page(cards, shots, gallery, people):
    sec = defaultdict(list)
    for c in cards:
        sec[c["section"]].append(c)
    parts = []
    for s in ORDER:
        if not sec[s]:
            continue
        parts.append(f'<h2 id="{s}">{TITLES[s]} ({len(sec[s])})</h2><p class="intro">{esc(INTRO[s])}</p>')
        if s == "A" and not gallery:
            parts.append('<p class="intro" style="color:#a35a00"><b>No pictures on this page.</b> The gallery '
                         'of people seen in 2+ videos and the stills on these cards are made only when the page '
                         'is built with <code>--videos_dir /path/to/videos</code>. Rebuild it with that option '
                         'before answering this section.</p>')
        if s == "A" and gallery:
            figs = "".join(f'<figure><img src="data:image/jpeg;base64,{shots[g["key"]]}"><b>{esc(g["person"])}</b> '
                           f'({esc(g["video"])})</figure>' for g in gallery if g["key"] in shots)
            parts.append(f'<details open><summary>Gallery: people seen in 2+ videos</summary><div class="gal">{figs}</div></details>')
        parts.extend(card_html(c, shots, people) for c in sec[s])
    nav = " ".join(f'<a href="#{s}">{s} ({len(sec[s])})</a>' for s in ORDER if sec[s])
    dl = "".join(f'<option value="{esc(p)}">' for p in people)
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>DyadASL review</title><style>{CSS}</style>"
            f"</head><body><header><h1>DyadASL review</h1><span class='prog' id='prog'></span>{nav}"
            f"<label><input type='checkbox' id='hide'> hide answered</label>"
            f"<button id='dl'>Download answers</button></header><main>"
            f"<p class='intro'>Answers are kept in this browser while you work. When done (or to stop for today), "
            f"click <b>Download answers</b> and send review_answers.csv.</p>{''.join(parts)}"
            f"<datalist id='people'>{dl}</datalist></main><script>{JS}</script></body></html>")


ORDER = "ANCFGED"
ANSWERS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "decisions", "review_answers")
# In these videos both annotators number lines by the same transcript line, so "tool 9" = line 9
SAME_NUMBERING = {"OaSmZgZIbeI"}


def answered_ids(folder=ANSWERS_DIR, sections="ACDEFGN"):
    """Card ids already answered in the saved answer files (decisions/review_answers/*.csv)."""
    out = set()
    if not os.path.isdir(folder):
        return out
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".csv"):
            for r in csv.DictReader(open(os.path.join(folder, fn), encoding="utf-8")):
                if (r.get("section") or "-") in sections and (r.get("answer") or r.get("start") or r.get("end")):
                    out.add(r["card_id"])
    return out


def hide_answered(cards, done, sections="ACDEFGN"):
    """Drop cards that were already answered (any of `sections`); returns (kept cards, number hidden)."""
    def key(c):
        lines = c["lines"]
        if c["video"] in SAME_NUMBERING and lines.startswith("tool "):
            lines = lines[5:]
        return f'{c["section"]}|{c["video"]}|{lines}'
    kept = [c for c in cards if c["section"] not in sections or (c["id"] not in done and key(c) not in done)]
    return kept, len(cards) - len(kept)


def make_cards(turns, names, with_disputed=True, spot_videos=(), answered=()):
    """answered: {(video, person)} already named in review A (decisions/signer_map.csv)."""
    named = [c for c in name_cards(turns, names) if (c["video"], c["title"].split(": ", 1)[1]) not in answered]
    cards = (named + new_label_cards(turns, names, answered) + pair_cards(turns) + suspicious_cards(turns)
             + tool_only_cards(turns) + spot_check_cards(turns, spot_videos) + partial_check_cards(turns)
             + (disputed_cards(turns) if with_disputed else []) + one_person_cards(turns))
    return cards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", required=True)
    ap.add_argument("--inventory", help="not needed any more (kept so old commands still run)")
    ap.add_argument("--names", required=True)
    ap.add_argument("--transcript_dir", help="ignored: annotation-first, transcripts are not used")
    ap.add_argument("--videos_dir")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--no_disputed", action="store_true")
    ap.add_argument("--out", default="review.html")
    ap.add_argument("--decisions", help="per-video decisions (default: the repo's file)")
    a = ap.parse_args()
    from signer_names import read_names
    from merge_annotations import DECISIONS, SIGNER_MAP, read_decisions, read_signer_map
    turns, names = read(a.turns), read_names(a.names)
    spot = [v for v, d in read_decisions(a.decisions or DECISIONS).items() if d == "use_tool_only"]
    answered = set(read_signer_map(SIGNER_MAP)[2])
    cards = make_cards(turns, names, not a.no_disputed, spot, answered)
    cards, hidden = hide_answered(cards, answered_ids())      # user, 2026-12-09: show only cards still to do
    if hidden:
        print(f"{hidden} card(s) already answered (saved in decisions/review_answers/) are not shown")
    shots, gallery = pictures(cards, turns, names, a.videos_dir, a.ffmpeg)
    people = sorted({r["person_id"] for r in names if ":" not in r["person_id"]})
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(build_page(cards, shots, gallery, people))
    n = Counter(c["section"] for c in cards)
    print(f"Wrote {a.out}: " + ", ".join(f"{TITLES[s]} {n[s]}" for s in ORDER)
          + (f"; {len(shots)} pictures" if shots else "; no pictures (give --videos_dir for section A)"))


if __name__ == "__main__":
    main()
