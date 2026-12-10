"""Light check of the crop plan: one card per flagged unit with 3 stills (start, middle, end) and the
crop box drawn in red. One click per card. No YouTube, no times (user, 2026-12-09).

Usage:
  python features/crop_check.py --plan crops_plan.csv --videos_dir /path/to/videos --out crop_check.html
The pictures are inside the HTML file, so it can be opened anywhere on its own. Answers are kept in the browser; "Download answers" saves crop_check_answers.csv
(columns: video, lines, shot, answer, note, x1, y1, x2, y2).

Camera cuts (user, 2026-12-10): the plan has one row per SHOT. A unit with one shot keeps its old card id
(video|lines), so answers given before still count. A unit with several shots gets one card per shot
(video|lines|shot), and a drawn box belongs to that shot only. Units that were answered before (saved
answers in decisions/crop_check/) and now have several shots come back once, one card per shot, because
the old answer was given on the one big box.
"""
import argparse
import base64
import csv
import html
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from people_index import find_ffmpeg, find_video  # noqa: E402

OPTIONS = [("ok", "box on the signer"), ("wrong_person", "wrong person"),
           ("not_visible", "signer not visible"), ("unsure", "unsure")]
# If the box is wrong, drag a new box on the MIDDLE picture: the answer becomes "drawn" with the box in
# video pixels (x1 y1 x2 y2), and cut_clips.py uses it for that unit (user, 2026-12-10).


def still_cmd(ff, video, t, box, out_jpg, width=360):
    """ffmpeg command: one frame at time t with the box drawn in red, scaled to `width` pixels."""
    x1, y1, x2, y2 = (int(float(v)) for v in box)
    draw = f"drawbox=x={x1}:y={y1}:w={max(x2 - x1, 1)}:h={max(y2 - y1, 1)}:color=red@0.9:t=4"
    return [ff, "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
            "-vf", f"{draw},scale={width}:-2", out_jpg]


def only_answered(rows, answers_csv, answer):
    """Plan rows whose saved answer (video, lines, shot) is `answer` (e.g. wrong_person, to draw boxes for)."""
    want = {(a["video"], a["lines"], a.get("shot") or "") for a in csv.DictReader(open(answers_csv, encoding="utf-8"))
            if a["answer"] == answer}
    return [r for r in rows if (r["video"], r["lines"], "" if str(r.get("n_shots") or "1") == "1" else str(r["shot"]))
            in want]


def card_id(r):
    if str(r.get("n_shots") or "1") == "1":
        return f"{r['video']}|{r['lines']}"
    return f"{r['video']}|{r['lines']}|{r['shot']}"


def cards_from_plan(rows, old_answers=()):
    """Flagged shots, plus every shot of a multi-shot unit that has an old (unit-level) answer."""
    recheck = {(r["video"], r["lines"]) for r in rows if str(r.get("n_shots") or "1") != "1"
               and (r["video"], r["lines"]) in old_answers}
    return [r for r in rows if r.get("flags") or (r["video"], r["lines"]) in recheck]


def frame_size(video, ff=None):
    """(width, height) of a video, from OpenCV if available, else from ffmpeg's stream line."""
    try:
        import cv2
        cap = cv2.VideoCapture(video)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w and h:
            return w, h
    except Exception:
        pass
    if ff:
        import re
        err = subprocess.run([ff, "-i", video], capture_output=True, text=True).stderr
        m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", err)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def times(r):
    s, e = float(r.get("shot_start") or r["start"]), float(r.get("shot_end") or r["end"])
    return [s + 0.1 * (e - s), (s + e) / 2, e - 0.1 * (e - s)]


def span(r):
    t = times(r)
    return (t[2] - t[0]) / 0.8


def shot_label(r):
    n = str(r.get("n_shots") or "1")
    return "" if n == "1" else f" <b>shot {r['shot']} of {n}</b>"


def inline(path):
    """A picture file -> a data: address, so the page works as one file (no picture folder needed)."""
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


def build_page(cards, img, sizes=None, videos=None):
    sizes, videos = sizes or {}, videos or {}
    js = """
const KEY='crop_check_v2'; let A=JSON.parse(localStorage.getItem(KEY)||'{}');
function save(){localStorage.setItem(KEY,JSON.stringify(A));count();}
function pick(id,v){A[id]=Object.assign(A[id]||{},{answer:v});save();
  document.querySelectorAll('[data-id="'+id+'"] button').forEach(b=>b.classList.toggle('on',b.dataset.v===v));}
function note(id,t){A[id]=Object.assign(A[id]||{},{note:t});save();}
function count(){const n=document.querySelectorAll('.card').length;
  const d=[...document.querySelectorAll('.card')].filter(c=>(A[c.dataset.id]||{}).answer).length;
  document.getElementById('n').textContent=d+' of '+n+' answered';
  document.querySelectorAll('.card').forEach(c=>c.classList.toggle('done',!!(A[c.dataset.id]||{}).answer));}
function dl(){let s='video,lines,shot,answer,note,x1,y1,x2,y2\\n';
  for(const [id,a] of Object.entries(A)){const [v,l,sh]=id.split('|');const b=a.box||['','','',''];
    s+=[v,l,sh||'',a.answer||'',(a.note||'').replace(/"/g,'""'),...b].map(x=>'"'+x+'"').join(',')+'\\n';}
  const b=new Blob([s],{type:'text/csv'});const u=document.createElement('a');
  u.href=URL.createObjectURL(b);u.download='crop_check_answers.csv';u.click();}
// drag a box on the middle picture -> answer "drawn", box in video pixels
let drag=null;
function ov(im){return im.parentNode.querySelector('.ov');}
function place(o,x1,y1,x2,y2){o.style.display='block';o.style.left=Math.min(x1,x2)+'px';o.style.top=Math.min(y1,y2)+'px';
  o.style.width=Math.abs(x2-x1)+'px';o.style.height=Math.abs(y2-y1)+'px';}
function down(e,id){const im=e.target;const r=im.getBoundingClientRect();
  drag={id,im,x:e.clientX-r.left,y:e.clientY-r.top};place(ov(im),drag.x,drag.y,drag.x,drag.y);e.preventDefault();}
function move(e){if(!drag)return;const r=drag.im.getBoundingClientRect();
  place(ov(drag.im),drag.x,drag.y,Math.min(Math.max(e.clientX-r.left,0),r.width),Math.min(Math.max(e.clientY-r.top,0),r.height));}
document.addEventListener('mousemove',move);
function up(e){if(!drag)return;const im=drag.im,r=im.getBoundingClientRect();
  const x2=e.clientX-r.left,y2=e.clientY-r.top,vw=+im.dataset.vw,vh=+im.dataset.vh;
  if(!vw){alert('video size unknown: cannot use a drawn box');drag=null;return;}
  const sx=vw/r.width,sy=vh/r.height,c=v=>Math.max(0,Math.round(v));
  const b=[c(Math.min(drag.x,x2)*sx),c(Math.min(drag.y,y2)*sy),c(Math.max(drag.x,x2)*sx),c(Math.max(drag.y,y2)*sy)];
  if(b[2]-b[0]>10&&b[3]-b[1]>10){A[drag.id]=Object.assign(A[drag.id]||{},{box:b});pick(drag.id,'drawn');show(drag.id);}
  drag=null;}
function show(id){const a=A[id]||{},card=document.querySelector('[data-id="'+id+'"]');if(!card)return;
  const el=card.querySelector('.bx');if(el)el.textContent=a.box?('your box (blue): '+a.box.join(' ')):'';
  const im=card.querySelector('img[data-vw]');if(!im||!a.box)return;
  const k=im.clientWidth/(+im.dataset.vw);place(ov(im),a.box[0]*k,a.box[1]*k,a.box[2]*k,a.box[3]*k);}
document.addEventListener('mouseup',up);
window.onload=()=>{for(const [id,a] of Object.entries(A)){if(a.answer)pick(id,a.answer);show(id);
  const t=document.querySelector('[data-id="'+id+'"] input');if(t&&a.note)t.value=a.note;}count();};
"""
    css = """body{font-family:sans-serif;margin:20px}.card{border:2px solid #e0a000;border-radius:8px;padding:10px;
margin:12px 0}.card.done{border-color:#2a2}.imgs img{margin-right:6px;border:1px solid #ccc}
button{margin:4px;padding:6px 10px}button.on{background:#2a2;color:#fff}.f{color:#a00}
.wrap{position:relative;display:inline-block;margin-right:6px}.wrap img{display:block;margin:0}
.ov{position:absolute;display:none;border:3px solid #0af;background:rgba(0,170,255,.12);pointer-events:none}"""
    parts = [f"<html><head><meta charset='utf-8'><title>Crop check</title><style>{css}</style>"
             f"<script>{js}</script></head><body><h2>Crop check</h2>"
             "<p>Is the red box on the person who is signing (the name shown)? If not, drag a new box around "
             "them on the <b>middle</b> picture. <span id='n'></span> "
             f"<button onclick='dl()'>Download answers</button></p>"]
    for r in cards:
        cid = card_id(r)
        vw, vh = sizes.get(r["video"], (0, 0))
        pics = img.get(cid, [])
        def tag(k, p):
            if k != 1:
                return f"<img src='{html.escape(p)}'>"
            return (f"<span class='wrap'><img src='{html.escape(p)}' data-vw='{vw}' data-vh='{vh}' "
                    f"style='cursor:crosshair' draggable='false' onmousedown=\"down(event,'{html.escape(cid)}')\" "
                    f"title='drag a box here if the red box is wrong'><div class='ov'></div></span>")
        ims = "".join(tag(k, p) for k, p in enumerate(pics))
        if cid in videos:
            ims += f"<br><video controls loop muted width='480' src='{videos[cid]}'></video>"
        btn = "".join(f"<button data-v='{v}' onclick=\"pick('{html.escape(cid)}','{v}')\">{lab}</button>"
                      for v, lab in OPTIONS)
        parts.append(f"<div class='card' data-id='{html.escape(cid)}'><b>{html.escape(r['video'])} line "
                     f"{html.escape(r['lines'])}</b>{shot_label(r)}: {html.escape(r['signer'])} "
                     f"({times(r)[0] - 0.1 * span(r):.1f}–{times(r)[2] + 0.1 * span(r):.1f} s) <span class='f'>{html.escape(r['flags'])}"
                     f"</span><div class='imgs'>{ims or '<i>no pictures</i>'}</div>{btn} "
                     f"<input placeholder='note' oninput=\"note('{html.escape(cid)}',this.value)\"> <span class='bx'></span></div>")
    return "\n".join(parts) + "</body></html>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="data-bin/dyadasl/crops/crops_plan.csv")
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--out", default="crop_check.html")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--only", help="answers csv: make cards only for shots with --answer there (e.g. to draw boxes)")
    ap.add_argument("--answer", default="wrong_person")
    ap.add_argument("--with_video", action="store_true", help="also play the video piece with the box drawn")
    ap.add_argument("--new_only", action="store_true",
                    help="only shots without a saved answer in decisions/crop_check/ (e.g. after a new plan)")
    a = ap.parse_args()
    from cut_clips import read_answers
    old = {(v, l) for (v, l, sh) in read_answers() if sh == ""}
    plan = list(csv.DictReader(open(a.plan, encoding="utf-8")))
    cards = only_answered(plan, a.only, a.answer) if a.only else cards_from_plan(plan, old)
    if a.new_only:
        from cut_clips import answer_for
        saved = read_answers()
        before = len(cards)
        cards = [c for c in cards if answer_for(c, saved) == ""]
        print(f"new only: {len(cards)} of {before} flagged shots have no saved answer", flush=True)
    drop_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "decisions", "v1_1_drop_videos.csv")
    if os.path.exists(drop_csv):                                   # videos removed from the dataset: no cards
        dropped = {r["video"] for r in csv.DictReader(open(drop_csv, encoding="utf-8"))}
        cards = [c for c in cards if c["video"] not in dropped]
    ff = find_ffmpeg(a.ffmpeg)
    img_dir = os.path.splitext(a.out)[0] + "_img"
    os.makedirs(img_dir, exist_ok=True)
    img, no_video, failed, sizes = {}, set(), 0, {}
    if not ff:
        print("NO PICTURES: ffmpeg not found. In this environment run  pip install imageio-ffmpeg  "
              "or give --ffmpeg /path/to/ffmpeg")
    for i, r in enumerate(cards, 1):
        if i % 25 == 0 or i == len(cards):
            print(f"pictures: {i}/{len(cards)} cards", flush=True)
        cid = card_id(r)
        video = find_video(a.videos_dir, r["video"])
        if not video:
            no_video.add(r["video"])
        if not (ff and video and r["x1"] != ""):
            continue
        if r["video"] not in sizes:
            sizes[r["video"]] = frame_size(video, ff) or (0, 0)
        for k, t in enumerate(times(r)):
            box = "-".join(str(int(float(r[c]))) for c in ("x1", "y1", "x2", "y2"))   # new box -> new picture
            name = f"{cid.replace('|', '_').replace(' ', '')}_{box}_{k}.jpg"
            out = os.path.join(img_dir, name)
            if not os.path.exists(out):
                res = subprocess.run(still_cmd(ff, video, t, (r["x1"], r["y1"], r["x2"], r["y2"]), out),
                                     capture_output=True, text=True)
                if res.returncode != 0 and not failed:
                    print("ffmpeg failed, first error:", res.stderr.strip()[:300])
                failed += res.returncode != 0
            if os.path.exists(out):
                img.setdefault(cid, []).append(inline(out))
    vids = {}
    if a.with_video and ff:
        from crop_sample import clip_cmd
        for r in cards:
            video = find_video(a.videos_dir, r["video"])
            if not video:
                continue
            out = os.path.join(img_dir, card_id(r).replace("|", "_").replace(" ", "") + ".mp4")
            if subprocess.run(clip_cmd(ff, video, [r], out), capture_output=True).returncode == 0:
                vids[card_id(r)] = "data:video/mp4;base64," + base64.b64encode(open(out, "rb").read()).decode()
        print(f"video pieces: {len(vids)} of {len(cards)}", flush=True)
    open(a.out, "w", encoding="utf-8").write(build_page(cards, img, sizes, vids))
    if no_video:
        print(f"NO PICTURES for {len(no_video)} video(s): not found in {a.videos_dir}: {' '.join(sorted(no_video))}")
    print(f"Wrote {a.out}: {len(cards)} flagged units, pictures for {len(img)} (ffmpeg: {ff})")


if __name__ == "__main__":
    main()
