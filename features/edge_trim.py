"""Edge trim: when the picture switches to the other person just before a unit ends (or just after it starts),
the edge piece belongs to the neighbouring turn (crop sample 2026-12-10: 5XDn22CL-ig 57, bZsC1UP5uWw 365-366).

Before using the rule, its limit is measured (user, 2026-12-10: "verify a few samples first"):
  --list   all candidate trims in all videos, counted by size
  --page   16 sample cases (4 per size bin); each clip shows 2 s before and after the switch, one question:
           "Does the signer still sign after the cut?" (end) / "...already sign before it?" (start);
           "no" = trim is safe  -> edge_trim_answers.csv
A candidate = a camera cut (choose_signer.find_cuts) within WINDOW s of a unit's end, where a unit by ANOTHER
signer starts within SLACK s of the cut (mirror at the start: the other signer's unit ends near the cut).

Usage:
  python features/edge_trim.py --dataset dataset/dyadasl_v1.csv --tracks_dir tracks/ --list
  python features/edge_trim.py --dataset dataset/dyadasl_v1.csv --tracks_dir tracks/ --page edge_trim.html \\
      --videos_dir DIR
"""
import argparse
import base64
import csv
import html
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
sys.path.insert(0, HERE)
from people_index import find_ffmpeg, find_video  # noqa: E402
import choose_signer as cs  # noqa: E402

WINDOW = 2.5      # look this far from the unit edge (wider than any limit we may pick, to see the spread)
SLACK = 1.0       # the other signer's turn must start (or end) within this many seconds of the cut
BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, WINDOW)]
PER_BIN = 4
SEED = 2026
SHOW = 2.0        # seconds shown before and after the switch


def candidates(units, cuts):
    """units: dataset rows of one video. -> [dict(video, lines, signer, side, cut, trim, other)]"""
    out = []
    for u in units:
        s, e = float(u["start"]), float(u["end"])
        others = [o for o in units if o["signer"] != u["signer"]]
        end_cuts = [(c, o) for c in cuts if max(s, e - WINDOW) < c < e for o in others
                    if abs(float(o["start"]) - c) <= SLACK]
        start_cuts = [(c, o) for c in cuts if s < c <= min(e, s + WINDOW) for o in others
                      if abs(float(o["end"]) - c) <= SLACK]
        if end_cuts:
            c, o = min(end_cuts, key=lambda co: abs(float(co[1]["start"]) - co[0]))
            out.append(dict(video=u["video"], lines=u["lines"], signer=u["signer"], side="end", cut=c,
                            trim=round(e - c, 3), other=f"{o['lines']} {o['signer']}"))
        if start_cuts:
            c, o = min(start_cuts, key=lambda co: abs(float(co[1]["end"]) - co[0]))
            out.append(dict(video=u["video"], lines=u["lines"], signer=u["signer"], side="start", cut=c,
                            trim=round(c - s, 3), other=f"{o['lines']} {o['signer']}"))
    return out


def bin_of(trim):
    return next(k for k, (a, b) in enumerate(BINS) if a <= trim < b or (k == len(BINS) - 1 and trim <= b))


def sample(cands, per_bin=PER_BIN, seed=SEED):
    rng = random.Random(seed)
    by = defaultdict(list)
    for c in sorted(cands, key=lambda c: (c["video"], c["lines"], c["side"])):
        by[bin_of(c["trim"])].append(c)
    out = []
    for k in range(len(BINS)):
        group = by[k][:]
        rng.shuffle(group)
        out += group[:per_bin]
    return out


def clip_cmd(ff, video, cut, out, width=480):
    """2 s before and after the cut; a red bar on top before the cut, a green bar after it."""
    a = max(0.0, cut - SHOW)
    t = cut - a
    bars = (f"scale={width}:-2,drawbox=x=0:y=0:w=iw:h=14:color=red:t=fill:enable='lt(t,{t:.3f})',"
            f"drawbox=x=0:y=0:w=iw:h=14:color=green:t=fill:enable='gte(t,{t:.3f})'")
    return [ff, "-y", "-loglevel", "error", "-ss", f"{a:.3f}", "-to", f"{cut + SHOW:.3f}", "-i", video,
            "-vf", bars, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-crf", "30", out]


def build_page(cases, clips):
    js = """
const KEY='edge_trim_v2'; let A=JSON.parse(localStorage.getItem(KEY)||'{}');
function save(){localStorage.setItem(KEY,JSON.stringify(A));show();}
function pick(id,v){A[id]=Object.assign(A[id]||{},{answer:v});save();}
function note(id,t){A[id]=Object.assign(A[id]||{},{note:t});localStorage.setItem(KEY,JSON.stringify(A));}
function show(){let d=0;document.querySelectorAll('.card').forEach(c=>{const a=A[c.dataset.id]||{};
  c.querySelectorAll('button').forEach(b=>b.classList.toggle('on',a.answer===b.dataset.v));
  c.classList.toggle('done',!!a.answer);d+=!!a.answer;});
  document.getElementById('n').textContent=d+' of '+document.querySelectorAll('.card').length+' done';}
function dl(){let s='video,lines,side,trim,answer,note\\n';
  document.querySelectorAll('.card').forEach(c=>{const a=A[c.dataset.id]||{};const p=c.dataset.id.split('|');
    s+=[...p,c.dataset.trim,a.answer||'',(a.note||'').replace(/"/g,'""')].map(x=>'"'+x+'"').join(',')+'\\n';});
  const b=new Blob([s],{type:'text/csv'});const u=document.createElement('a');
  u.href=URL.createObjectURL(b);u.download='edge_trim_answers.csv';u.click();}
window.onload=()=>{for(const [id,a] of Object.entries(A)){const t=document.querySelector('[data-id="'+id+'"] input');
  if(t&&a.note)t.value=a.note;}show();};
"""
    css = """body{font-family:sans-serif;margin:20px}.card{border:2px solid #e0a000;border-radius:8px;padding:10px;
margin:12px 0}.card.done{border-color:#2a2}button{margin:2px 4px;padding:4px 10px}button.on{background:#2a2;color:#fff}
video{display:block;margin:6px 0}"""
    parts = [f"<html><head><meta charset='utf-8'><title>Edge trim check</title><style>{css}</style><script>{js}"
             "</script></head><body><h2>Edge trim check</h2><p>Each clip is 4 s with a camera cut in the middle "
             "(at 2 s): <b style='color:red'>red bar</b> = before the cut, <b style='color:green'>green bar</b> = "
             "after it. Just say what you see: does the named signer sign in the part the question asks about? <span id='n'></span> <button onclick='dl()'>Download answers</button></p>"]
    for k, c in enumerate(cases, 1):
        cid = f"{c['video']}|{c['lines']}|{c['side']}"
        src = clips.get(cid)
        media = f"<video controls loop muted width='480' src='{src}'></video>" if src else "<i>no clip</i>"
        name = html.escape(c["signer"])
        if c["side"] == "end":
            q = (f"Does <b>{name}</b> still sign <b>after</b> the cut (green bar)?")
        else:
            q = (f"Does <b>{name}</b> already sign <b>before</b> the cut (red bar)?")
        btn = "".join(f"<button data-v='{v}' onclick=\"pick('{html.escape(cid)}','{v}')\">{lab}</button>"
                      for v, lab in (("yes", "yes, signs there"), ("no", "no, doesn't sign there"), ("unsure", "unsure")))
        parts.append(f"<div class='card' data-id='{html.escape(cid)}' data-trim='{c['trim']}'><b>{k}. "
                     f"{html.escape(c['video'])} line {html.escape(c['lines'])}</b>: {name}. The annotated unit "
                     + (f"ends {c['trim']:.1f} s after the cut" if c["side"] == "end" else
                        f"starts {c['trim']:.1f} s before the cut")
                     + f"; next to it is {html.escape(c['other'])}'s turn.{media}{q}<br>{btn} "
                     f"<input placeholder='note' size='50' oninput=\"note('{html.escape(cid)}',this.value)\"></div>")
    return "\n".join(parts) + "</body></html>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv")
    ap.add_argument("--tracks_dir", default="data-bin/dyadasl/crops/tracks")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--page")
    ap.add_argument("--videos_dir")
    ap.add_argument("--ffmpeg")
    a = ap.parse_args()
    units = defaultdict(list)
    for r in csv.DictReader(open(a.dataset, encoding="utf-8")):
        units[r["video"]].append(r)
    cands = []
    for v in sorted(units):
        p = os.path.join(a.tracks_dir, f"{v}.csv")
        if os.path.exists(p):
            cands += candidates(units[v], cs.find_cuts(cs.load_tracks(p)))
    n = Counter(bin_of(c["trim"]) for c in cands)
    print(f"{len(cands)} candidate trims ({sum(c['side'] == 'end' for c in cands)} at the end, "
          f"{sum(c['side'] == 'start' for c in cands)} at the start) in {len({c['video'] for c in cands})} videos")
    for k, (lo, hi) in enumerate(BINS):
        print(f"  would cut {lo}-{hi} s: {n[k]}")
    if a.page:
        ff = find_ffmpeg(a.ffmpeg)
        if not (ff and a.videos_dir):
            sys.exit("--page needs --videos_dir and ffmpeg")
        cases = sample(cands)
        tmp = os.path.splitext(a.page)[0] + "_clips"
        os.makedirs(tmp, exist_ok=True)
        clips = {}
        for c in cases:
            video = find_video(a.videos_dir, c["video"])
            cid = f"{c['video']}|{c['lines']}|{c['side']}"
            out = os.path.join(tmp, cid.replace("|", "_").replace(" ", "_") + ".mp4")
            if video and subprocess.run(clip_cmd(ff, video, c["cut"], out), capture_output=True).returncode == 0:
                clips[cid] = "data:video/mp4;base64," + base64.b64encode(open(out, "rb").read()).decode()
        open(a.page, "w", encoding="utf-8").write(build_page(cases, clips))
        print(f"Wrote {a.page}: {len(cases)} cases, clips for {len(clips)}")


if __name__ == "__main__":
    main()
