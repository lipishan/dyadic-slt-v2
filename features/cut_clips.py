"""Step 1c: cut one clip per unit that shows only the signer.

For every unit in the crop plan (choose_signer.py):
  1. apply the crop-check answers (decisions/crop_check/*.csv, a later file wins):
       ok -> as planned; wrong_person -> the other visible person (most seen in the unit);
       not_visible -> no clip; unsure -> as planned, status says so
  2. snap start and end to hand movement (plan option c, approved 2026-12-02): within +-SNAP s, to the
     nearest change still -> moving (start) and moving -> still (end); "moving" = wrist speed above THR x the
     unit's median speed. No such change nearby (e.g. the signer goes straight on) -> the time is kept.
     The original times are kept in the manifest.
  3. add PAD_S seconds on both sides, then cut with ffmpeg (crop to the box, no sound).

Usage:
  python features/cut_clips.py --plan crops_plan.csv --tracks_dir tracks/ --videos_dir /path/to/videos \\
      --out_dir clips/
Writes clips/VIDEO/VIDEO__LINES.mp4 and clips/clips.csv (one row per unit; status ok / no_clip_* / ...).
A clip that already exists is not cut again, so a stopped run can resume.
"""
import argparse
import csv
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
sys.path.insert(0, HERE)
from people_index import find_ffmpeg, find_video  # noqa: E402
import choose_signer as cs  # noqa: E402

ANSWERS = os.path.join(HERE, "..", "decisions", "crop_check")
SNAP = 0.5      # seconds searched around each boundary (user, 2026-12-09: 1 s is too long)
THR = 0.3       # moving = wrist speed above this share of the unit's median speed
PAD_S = 0.3     # seconds added on both sides
MIN_LEN = 0.3   # a snapped clip shorter than this keeps the original times


def read_answers(folder=ANSWERS):
    """{(video, lines): answer}; a drawn box comes back as ('drawn', (x1, y1, x2, y2))."""
    out = {}
    for fn in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if fn.endswith(".csv"):
            for r in csv.DictReader(open(os.path.join(folder, fn), encoding="utf-8")):
                if r.get("answer") == "drawn" and r.get("x2"):
                    out[(r["video"], r["lines"])] = ("drawn", tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
                elif r.get("answer"):
                    out[(r["video"], r["lines"])] = r["answer"]
    return out


def apply_answer(row, answer, tracks):
    """-> (row with track/box possibly changed, status). Status 'no_clip_*' means: do not cut."""
    if not answer or answer == "ok":
        return row, "ok"
    if isinstance(answer, tuple) and answer[0] == "drawn":
        x1, y1, x2, y2 = answer[1]
        pw, ph = (x2 - x1) * cs.PAD, (y2 - y1) * cs.PAD
        row = dict(row, x1=round(max(0.0, x1 - pw), 1), y1=round(max(0.0, y1 - ph), 1),
                   x2=round(x2 + pw, 1), y2=round(y2 + ph, 1))
        # the snap still needs a person: take the tracked person whose box overlaps the drawn one most
        cand = cs.candidates(tracks, float(row["start"]), float(row["end"]))
        def ov(b):
            return max(0.0, min(b[2], x2) - max(b[0], x1)) * max(0.0, min(b[3], y2) - max(b[1], y1))
        if cand:
            best = max(cand, key=lambda t: ov(cand[t]))
            row["track_id"] = best if ov(cand[best]) > 0 else row["track_id"]
        return row, "ok_drawn_box"
    if answer == "not_visible":
        return row, "no_clip_signer_not_visible"
    if answer == "unsure":
        return row, "check_unsure"
    if answer == "wrong_person":
        cand = cs.candidates(tracks, float(row["start"]), float(row["end"]))
        others = {t: b for t, b in cand.items() if str(t) != str(row["track_id"])}
        if not others:
            return row, "no_clip_wrong_person_no_other"
        seen = {t: sum(1 for r in tracks[t] if float(row["start"]) <= r["time"] <= float(row["end"]))
                for t in others}
        tid = max(others, key=seen.get)
        row = dict(row, track_id=tid)
        row["x1"], row["y1"], row["x2"], row["y2"] = others[tid]
        return row, "ok_other_person"
    return row, f"check_{answer}"


def speeds(rows):
    """[(time, wrist speed in box-heights per second)] between consecutive frames of one person."""
    out = []
    for a, b in zip(rows, rows[1:]):
        dt = b["time"] - a["time"]
        if dt <= 0 or dt > 1.0:
            continue
        h = max((a["y2"] - a["y1"] + b["y2"] - b["y1"]) / 2, 1.0)
        v = sum(math.hypot(b[f"{w}_x"] - a[f"{w}_x"], b[f"{w}_y"] - a[f"{w}_y"]) / h
                for w in ("lw", "rw") if (a[f"{w}_c"] or 0) >= 0.3 and (b[f"{w}_c"] or 0) >= 0.3)
        out.append(((a["time"] + b["time"]) / 2, v / dt))
    return out


def snap(rows, start, end):
    """Snap start/end to the first/last movement within +-SNAP s. Falls back to the given times."""
    sp = speeds([r for r in rows if start - SNAP <= r["time"] <= end + SNAP])
    inside = sorted(v for t, v in sp if start <= t <= end)
    if not inside:
        return start, end, False
    thr = THR * inside[len(inside) // 2]
    # only real changes count: still -> moving near the start, moving -> still near the end.
    # If the signer moves straight through a boundary (e.g. the next sentence of the same turn), keep it.
    onsets = [b[0] for a, b in zip(sp, sp[1:]) if a[1] <= thr < b[1] and abs(b[0] - start) <= SNAP]
    offsets = [a[0] for a, b in zip(sp, sp[1:]) if a[1] > thr >= b[1] and abs(a[0] - end) <= SNAP]
    s2 = min(onsets, key=lambda t: abs(t - start), default=start)
    e2 = min(offsets, key=lambda t: abs(t - end), default=end)
    if e2 - s2 < MIN_LEN:
        return start, end, False
    return round(s2, 3), round(e2, 3), (s2, e2) != (start, end)


def clip_name(video, lines):
    return f"{video}__{lines.replace(' ', '_')}.mp4"


def cut_cmd(ff, video, start, end, box, out):
    """ffmpeg: [start, end] cropped to the box (kept inside the frame, even size), H.264, no sound."""
    x1, y1, x2, y2 = (int(float(v)) for v in box)
    w, h = max(x2 - x1, 2), max(y2 - y1, 2)
    crop = (f"crop=w='trunc(min({w},iw-{x1})/2)*2':h='trunc(min({h},ih-{y1})/2)*2':x={x1}:y={y1}")
    return [ff, "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", video,
            "-vf", crop, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", out]


FIELDS = ["video", "lines", "signer", "target", "status", "clip", "clip_start", "clip_end", "start", "end",
          "snapped", "track_id", "x1", "y1", "x2", "y2", "flags", "check_answer"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="crops_plan.csv")
    ap.add_argument("--tracks_dir", default="tracks")
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--out_dir", default="clips")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--dry_run", action="store_true", help="write clips.csv only, cut nothing")
    a = ap.parse_args()
    ff = find_ffmpeg(a.ffmpeg)
    if not ff and not a.dry_run:
        sys.exit("ffmpeg not found: pip install imageio-ffmpeg, or give --ffmpeg")
    answers = read_answers()
    plan = list(csv.DictReader(open(a.plan, encoding="utf-8")))
    tracks_cache, out_rows = {}, []
    from collections import Counter
    for r in plan:
        v = r["video"]
        if v not in tracks_cache:
            p = os.path.join(a.tracks_dir, f"{v}.csv")
            tracks_cache = {v: cs.load_tracks(p) if os.path.exists(p) else {}}
        tracks = tracks_cache[v]
        ans = answers.get((v, r["lines"]), "")
        r, status = apply_answer(r, ans, tracks)
        row = dict(r, status=status, check_answer=ans[0] if isinstance(ans, tuple) else ans,
                   clip="", clip_start="", clip_end="", snapped="")
        if r["track_id"] == "" and r["x1"] == "" and not status.startswith("no_clip"):
            row["status"] = "no_clip_nobody_tracked"
        if not row["status"].startswith("no_clip"):
            s, e = float(r["start"]), float(r["end"])
            s2, e2, snapped = snap(tracks.get(int(r["track_id"]), []) if r["track_id"] != "" else [], s, e)
            s2, e2 = max(0.0, s2 - PAD_S), e2 + PAD_S
            rel = os.path.join(v, clip_name(v, r["lines"]))
            row.update(clip=rel, clip_start=f"{s2:.3f}", clip_end=f"{e2:.3f}", snapped="yes" if snapped else "")
            out = os.path.join(a.out_dir, rel)
            video = find_video(a.videos_dir, v)
            if not video:
                row["status"] = "no_clip_video_not_found"
                row["clip"] = ""
            elif not a.dry_run and not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                res = subprocess.run(cut_cmd(ff, video, s2, e2, (r["x1"], r["y1"], r["x2"], r["y2"]), out + ".part.mp4"),
                                     capture_output=True, text=True)
                if res.returncode == 0:
                    os.replace(out + ".part.mp4", out)
                else:
                    row["status"] = "no_clip_ffmpeg_error"
                    row["clip"] = ""
                    print(f"{v} {r['lines']}: ffmpeg error: {res.stderr.strip()[:200]}")
        out_rows.append(row)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "clips.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    c = Counter(r["status"] for r in out_rows)
    print(f"{len(out_rows)} units: " + ", ".join(f"{k} {n}" for k, n in c.most_common())
          + f"; snapped {sum(r['snapped'] == 'yes' for r in out_rows)}")
    print(f"Wrote {os.path.join(a.out_dir, 'clips.csv')}" + (" (dry run, no clips cut)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
