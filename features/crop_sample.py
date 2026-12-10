"""Answer key for the crop method (plan before fixing, user 2026-12-10).

A fixed random sample of units (half flagged, half not, at most PER_VIDEO per video). For each unit the page
plays the uncut video piece with the planned box(es) drawn in red, and asks four yes/no questions:
  change     does the picture change during the clip (camera cut, or one person <-> split screen)?
  visible    is the signer visible the whole time?
  on_signer  is the red box on the signer the whole time?
  inside     are the signer's hands and face inside the red box?
"Download answers" saves crop_sample_answers.csv. Then --score compares the answers with the plan.

Usage:
  python features/crop_sample.py --plan crops_plan.csv --videos_dir DIR --out crop_sample.html
  python features/crop_sample.py --plan crops_plan.csv --score crop_sample_answers.csv
"""
import argparse
import base64
import csv
import html
import os
import random
import subprocess
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from people_index import find_ffmpeg, find_video  # noqa: E402

N = 40
PER_VIDEO = 3
SEED = 2026
QUESTIONS = [("change", "Does the picture change during the clip (camera cut, or one person / split screen)?"),
             ("visible", "Is the signer visible the whole time?"),
             ("on_signer", "Is the red box on the signer the whole time?"),
             ("inside", "Are the signer's hands and face inside the red box?")]


def units_of(plan):
    """{(video, lines): [shot rows]} in plan order."""
    out = defaultdict(list)
    for r in plan:
        out[(r["video"], r["lines"])].append(r)
    return dict(out)


def pick(units, n=N, per_video=PER_VIDEO, seed=SEED):
    """Half flagged, half not; at most per_video per video. Same plan -> same sample."""
    rng = random.Random(seed)
    keys = sorted(units)
    rng.shuffle(keys)
    flagged = [k for k in keys if any(r["flags"] for r in units[k])]
    clean = [k for k in keys if k not in set(flagged)]
    out, per = [], defaultdict(int)
    for group, want in ((flagged, n // 2), (clean, n - n // 2)):
        got = 0
        for k in group:
            if got == want:
                break
            if per[k[0]] < per_video:
                out.append(k)
                per[k[0]] += 1
                got += 1
    return out


def clip_cmd(ff, video, shots, out, width=480):
    """The uncut piece of the unit with each shot's box drawn in red while that shot is on."""
    s, e = float(shots[0]["start"]), float(shots[0]["end"])
    boxes = []
    for r in shots:
        if r["x1"] == "":
            continue
        x1, y1, x2, y2 = (int(float(r[c])) for c in ("x1", "y1", "x2", "y2"))
        a = float(r.get("shot_start") or s) - s
        b = float(r.get("shot_end") or e) - s
        boxes.append(f"drawbox=x={x1}:y={y1}:w={max(x2 - x1, 1)}:h={max(y2 - y1, 1)}:color=red@0.9:t=4"
                     f":enable='between(t,{a:.3f},{b:.3f})'")
    vf = ",".join(boxes + [f"scale={width}:-2"])
    return [ff, "-y", "-loglevel", "error", "-ss", f"{s:.3f}", "-to", f"{e:.3f}", "-i", video, "-vf", vf,
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "30", out]


def build_page(sample, units, clips):
    js = """
const KEY='crop_sample_v1'; let A=JSON.parse(localStorage.getItem(KEY)||'{}');
function pick(id,q,v){A[id]=Object.assign(A[id]||{},{[q]:v});localStorage.setItem(KEY,JSON.stringify(A));show();}
function note(id,t){A[id]=Object.assign(A[id]||{},{note:t});localStorage.setItem(KEY,JSON.stringify(A));}
const QS=%s;
function show(){let d=0;document.querySelectorAll('.card').forEach(c=>{const a=A[c.dataset.id]||{};
  c.querySelectorAll('button').forEach(b=>b.classList.toggle('on',a[b.dataset.q]===b.dataset.v));
  const ok=QS.every(q=>a[q]);c.classList.toggle('done',ok);d+=ok;});
  document.getElementById('n').textContent=d+' of '+document.querySelectorAll('.card').length+' done';}
function dl(){let s='video,lines,'+QS.join(',')+',note\\n';
  document.querySelectorAll('.card').forEach(c=>{const a=A[c.dataset.id]||{};const [v,l]=c.dataset.id.split('|');
    s+=[v,l,...QS.map(q=>a[q]||''),(a.note||'').replace(/"/g,'""')].map(x=>'"'+x+'"').join(',')+'\\n';});
  const b=new Blob([s],{type:'text/csv'});const u=document.createElement('a');
  u.href=URL.createObjectURL(b);u.download='crop_sample_answers.csv';u.click();}
window.onload=()=>{for(const [id,a] of Object.entries(A)){const t=document.querySelector('[data-id="'+id+'"] input');
  if(t&&a.note)t.value=a.note;}show();};
""" % ("[" + ",".join(f"'{q}'" for q, _ in QUESTIONS) + "]")
    css = """body{font-family:sans-serif;margin:20px}.card{border:2px solid #e0a000;border-radius:8px;padding:10px;
margin:12px 0}.card.done{border-color:#2a2}button{margin:2px 4px;padding:4px 10px}button.on{background:#2a2;color:#fff}
.q{margin:4px 0}video{display:block;margin:6px 0}"""
    parts = [f"<html><head><meta charset='utf-8'><title>Crop sample</title><style>{css}</style><script>{js}"
             "</script></head><body><h2>Crop sample (answer key)</h2><p>Watch each clip (you can replay it) and "
             "answer the four questions. <span id='n'></span> <button onclick='dl()'>Download answers</button></p>"]
    for k, (v, l) in enumerate(sample, 1):
        cid = f"{v}|{l}"
        r = units[(v, l)][0]
        src = clips.get(cid)
        media = (f"<video controls loop muted width='480' src='{src}'></video>" if src else "<i>no clip</i>")
        qs = "".join(f"<div class='q'>{html.escape(t)} "
                     + "".join(f"<button data-q='{q}' data-v='{a}' onclick=\"pick('{html.escape(cid)}','{q}','{a}')\">"
                               f"{a}</button>" for a in ("yes", "no")) + "</div>" for q, t in QUESTIONS)
        parts.append(f"<div class='card' data-id='{html.escape(cid)}'><b>{k}. {html.escape(v)} line {html.escape(l)}"
                     f"</b>: signer <b>{html.escape(r['signer'])}</b> ({float(r['start']):.1f}–{float(r['end']):.1f} s)"
                     f"{media}{qs}<input placeholder='note' size='60' oninput=\"note('{html.escape(cid)}',this.value)\">"
                     "</div>")
    return "\n".join(parts) + "</body></html>"


def score(units, answers):
    """Compare the answer key with the plan. -> list of (measure, right, total, wrong units)."""
    rows = [a for a in answers if all(a.get(q) for q, _ in QUESTIONS)]
    out = []

    def add(name, cases):
        wrong = [f"{a['video']} {a['lines']}" for a, ok in cases if not ok]
        out.append((name, len(cases) - len(wrong), len(cases), wrong))

    have = [(a, units.get((a["video"], a["lines"]))) for a in rows]
    have = [(a, u) for a, u in have if u]
    handled = lambda u: len(u) > 1 or bool(u[0].get("trim"))         # split into shots, or trimmed at the edge
    add("change found (truth: picture changes; split into shots or trimmed)",
        [(a, handled(u)) for a, u in have if a["change"] == "yes"])
    add("no false change (truth: no change)",
        [(a, len(u) == 1) for a, u in have if a["change"] == "no"])
    add("box on the signer", [(a, a["on_signer"] == "yes") for a, u in have])
    add("hands and face inside the box", [(a, a["inside"] == "yes") for a, u in have])
    flagged = lambda u: any(r["flags"] for r in u)
    bad = [(a, u) for a, u in have if a["on_signer"] == "no" or a["inside"] == "no" or a["visible"] == "no"]
    add("problem units that are flagged or trimmed", [(a, flagged(u) or bool(u[0].get("trim"))) for a, u in bad])
    add("all-correct units overall", [(a, a["on_signer"] == "yes" and a["inside"] == "yes") for a, u in have])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="data-bin/dyadasl/crops/crops_plan.csv")
    ap.add_argument("--videos_dir")
    ap.add_argument("--out", default="crop_sample.html")
    ap.add_argument("--score", help="crop_sample_answers.csv: compare with the plan instead of building")
    ap.add_argument("--ffmpeg")
    a = ap.parse_args()
    units = units_of(list(csv.DictReader(open(a.plan, encoding="utf-8"))))
    if a.score:
        answers = list(csv.DictReader(open(a.score, encoding="utf-8")))
        for name, right, total, wrong in score(units, answers):
            print(f"{name}: {right} of {total}" + (f"   wrong: {', '.join(wrong)}" if wrong else ""))
        for x in answers:
            u = units.get((x["video"], x["lines"]))
            if u and (u[0].get("trim") or len(u) > 1):
                print(f"  {x['video']} {x['lines']}: {len(u)} shot(s)" + (f", trimmed {u[0]['trim']}" if u[0].get("trim") else ""))
        return
    if not a.videos_dir:
        sys.exit("give --videos_dir (or --score)")
    ff = find_ffmpeg(a.ffmpeg)
    if not ff:
        sys.exit("ffmpeg not found: pip install imageio-ffmpeg, or give --ffmpeg")
    sample = pick(units)
    tmp = os.path.splitext(a.out)[0] + "_clips"
    os.makedirs(tmp, exist_ok=True)
    clips = {}
    for v, l in sample:
        video = find_video(a.videos_dir, v)
        if not video:
            print(f"video not found: {v}")
            continue
        out = os.path.join(tmp, f"{v}_{l.replace(' ', '_')}.mp4")
        res = subprocess.run(clip_cmd(ff, video, units[(v, l)], out), capture_output=True, text=True)
        if res.returncode == 0:
            clips[f"{v}|{l}"] = "data:video/mp4;base64," + base64.b64encode(open(out, "rb").read()).decode()
        else:
            print(f"{v} {l}: ffmpeg error: {res.stderr.strip()[:200]}")
    open(a.out, "w", encoding="utf-8").write(build_page(sample, units, clips))
    print(f"Wrote {a.out}: {len(sample)} units from {len({v for v, _ in sample})} videos, clips for {len(clips)}")


if __name__ == "__main__":
    main()
