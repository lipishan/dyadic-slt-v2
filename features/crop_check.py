"""Light check of the crop plan: one card per flagged unit with 3 stills (start, middle, end) and the
crop box drawn in red. One click per card. No YouTube, no times (user, 2026-12-09).

Usage:
  python features/crop_check.py --plan crops_plan.csv --videos_dir /path/to/videos --out crop_check.html
The pictures are inside the HTML file, so it can be opened anywhere on its own. Answers are kept in the browser; "Download answers" saves crop_check_answers.csv
(columns: video, lines, answer, note).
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


def still_cmd(ff, video, t, box, out_jpg, width=360):
    """ffmpeg command: one frame at time t with the box drawn in red, scaled to `width` pixels."""
    x1, y1, x2, y2 = (int(float(v)) for v in box)
    draw = f"drawbox=x={x1}:y={y1}:w={max(x2 - x1, 1)}:h={max(y2 - y1, 1)}:color=red@0.9:t=4"
    return [ff, "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
            "-vf", f"{draw},scale={width}:-2", out_jpg]


def cards_from_plan(rows):
    return [r for r in rows if r.get("flags")]


def times(r):
    s, e = float(r["start"]), float(r["end"])
    return [s + 0.1 * (e - s), (s + e) / 2, e - 0.1 * (e - s)]


def inline(path):
    """A picture file -> a data: address, so the page works as one file (no picture folder needed)."""
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


def build_page(cards, img):
    js = """
const KEY='crop_check_v1'; let A=JSON.parse(localStorage.getItem(KEY)||'{}');
function save(){localStorage.setItem(KEY,JSON.stringify(A));count();}
function pick(id,v){A[id]=Object.assign(A[id]||{},{answer:v});save();
  document.querySelectorAll('[data-id="'+id+'"] button').forEach(b=>b.classList.toggle('on',b.dataset.v===v));}
function note(id,t){A[id]=Object.assign(A[id]||{},{note:t});save();}
function count(){const n=document.querySelectorAll('.card').length;
  const d=[...document.querySelectorAll('.card')].filter(c=>(A[c.dataset.id]||{}).answer).length;
  document.getElementById('n').textContent=d+' of '+n+' answered';
  document.querySelectorAll('.card').forEach(c=>c.classList.toggle('done',!!(A[c.dataset.id]||{}).answer));}
function dl(){let s='video,lines,answer,note\\n';
  for(const [id,a] of Object.entries(A)){const [v,l]=id.split('|');
    s+=[v,l,a.answer||'',(a.note||'').replace(/"/g,'""')].map(x=>'"'+x+'"').join(',')+'\\n';}
  const b=new Blob([s],{type:'text/csv'});const u=document.createElement('a');
  u.href=URL.createObjectURL(b);u.download='crop_check_answers.csv';u.click();}
window.onload=()=>{for(const [id,a] of Object.entries(A)){if(a.answer)pick(id,a.answer);
  const t=document.querySelector('[data-id="'+id+'"] input');if(t&&a.note)t.value=a.note;}count();};
"""
    css = """body{font-family:sans-serif;margin:20px}.card{border:2px solid #e0a000;border-radius:8px;padding:10px;
margin:12px 0}.card.done{border-color:#2a2}.imgs img{margin-right:6px;border:1px solid #ccc}
button{margin:4px;padding:6px 10px}button.on{background:#2a2;color:#fff}.f{color:#a00}"""
    parts = [f"<html><head><meta charset='utf-8'><title>Crop check</title><style>{css}</style>"
             f"<script>{js}</script></head><body><h2>Crop check</h2>"
             f"<p>Is the red box on the person who is signing (the name shown)? <span id='n'></span> "
             f"<button onclick='dl()'>Download answers</button></p>"]
    for r in cards:
        cid = f"{r['video']}|{r['lines']}"
        ims = "".join(f"<img src='{html.escape(p)}'>" for p in img.get(cid, []))
        btn = "".join(f"<button data-v='{v}' onclick=\"pick('{html.escape(cid)}','{v}')\">{lab}</button>"
                      for v, lab in OPTIONS)
        parts.append(f"<div class='card' data-id='{html.escape(cid)}'><b>{html.escape(r['video'])} line "
                     f"{html.escape(r['lines'])}</b>: {html.escape(r['signer'])} "
                     f"({float(r['start']):.1f}–{float(r['end']):.1f} s) <span class='f'>{html.escape(r['flags'])}"
                     f"</span><div class='imgs'>{ims or '<i>no pictures</i>'}</div>{btn} "
                     f"<input placeholder='note' oninput=\"note('{html.escape(cid)}',this.value)\"></div>")
    return "\n".join(parts) + "</body></html>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="crops_plan.csv")
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--out", default="crop_check.html")
    ap.add_argument("--ffmpeg")
    a = ap.parse_args()
    cards = cards_from_plan(list(csv.DictReader(open(a.plan, encoding="utf-8"))))
    ff = find_ffmpeg(a.ffmpeg)
    img_dir = os.path.splitext(a.out)[0] + "_img"
    os.makedirs(img_dir, exist_ok=True)
    img, no_video, failed = {}, set(), 0
    if not ff:
        print("NO PICTURES: ffmpeg not found. In this environment run  pip install imageio-ffmpeg  "
              "or give --ffmpeg /path/to/ffmpeg")
    for r in cards:
        cid = f"{r['video']}|{r['lines']}"
        video = find_video(a.videos_dir, r["video"])
        if not video:
            no_video.add(r["video"])
        if not (ff and video and r["x1"] != ""):
            continue
        for k, t in enumerate(times(r)):
            name = f"{r['video']}_{r['lines'].replace(' ', '')}_{k}.jpg"
            out = os.path.join(img_dir, name)
            if not os.path.exists(out):
                res = subprocess.run(still_cmd(ff, video, t, (r["x1"], r["y1"], r["x2"], r["y2"]), out),
                                     capture_output=True, text=True)
                if res.returncode != 0 and not failed:
                    print("ffmpeg failed, first error:", res.stderr.strip()[:300])
                failed += res.returncode != 0
            if os.path.exists(out):
                img.setdefault(cid, []).append(inline(out))
    open(a.out, "w", encoding="utf-8").write(build_page(cards, img))
    if no_video:
        print(f"NO PICTURES for {len(no_video)} video(s): not found in {a.videos_dir}: {' '.join(sorted(no_video))}")
    print(f"Wrote {a.out}: {len(cards)} flagged units, pictures for {len(img)} (ffmpeg: {ff})")


if __name__ == "__main__":
    main()
