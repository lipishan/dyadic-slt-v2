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

Camera cuts (user, 2026-12-10): the plan has one row per shot. Each shot is cropped with its own box and
scaled to the size of the unit's largest shot (black bars keep the shape), and the shots are joined into
one clip. A shot answered "not_visible" is left out. Answers are per shot (column `shot`); an old answer
without a shot applies to units that have one shot. For a unit with several shots, an old drawn box is used
only for the shot that contains the unit's middle (where it was drawn); other old answers are not used,
and those units are shown again on the check page.

Usage:
  python features/cut_clips.py --plan crops_plan.csv --tracks_dir tracks/ --videos_dir /path/to/videos \\
      --out_dir clips/
Writes clips/VIDEO/VIDEO__LINES.mp4 and clips/clips.csv (one row per unit; status ok / no_clip_* / ...).
A clip that already exists is not cut again (a stopped run can resume), UNLESS the way it should be cut changed
since (e.g. a check-page answer gave a new box): clips.csv keeps a `cut_key` per clip (times + boxes), and a clip
whose key differs is cut again (user, 2026-12-10: cut everything first, check afterwards, then re-run).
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
    """{(video, lines, shot): answer}, shot '' for unit-level answers (pages before 2026-12-10);
    a drawn box comes back as ('drawn', (x1, y1, x2, y2))."""
    out = {}
    for fn in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if fn.endswith(".csv"):
            for r in csv.DictReader(open(os.path.join(folder, fn), encoding="utf-8")):
                key = (r["video"], r["lines"], r.get("shot") or "")
                if r.get("answer") == "drawn" and r.get("x2"):
                    out[key] = ("drawn", tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
                elif r.get("answer"):
                    out[key] = r["answer"]
    return out


def answer_for(row, answers):
    """The answer that applies to one shot row (see the top of this file)."""
    v, l = row["video"], row["lines"]
    n = str(row.get("n_shots") or "1")
    if n == "1":
        return answers.get((v, l, "1"), answers.get((v, l, ""), ""))
    if (v, l, str(row["shot"])) in answers:
        return answers[(v, l, str(row["shot"]))]
    old = answers.get((v, l, ""), "")
    mid = (float(row["start"]) + float(row["end"])) / 2
    if isinstance(old, tuple) and float(row["shot_start"]) <= mid <= float(row["shot_end"]):
        return old
    return ""


def span(row):
    return float(row.get("shot_start") or row["start"]), float(row.get("shot_end") or row["end"])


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
        cand = cs.candidates(tracks, *span(row))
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
        cand = cs.candidates(tracks, *span(row))
        others = {t: b for t, b in cand.items() if str(t) != str(row["track_id"])}
        if not others:
            return row, "no_clip_wrong_person_no_other"
        a, b = span(row)
        seen = {t: sum(1 for r in tracks[t] if a <= r["time"] <= b)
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
            "-vf", crop, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18", out]


def even(v):
    return max(2, int(v) // 2 * 2)


def cut_shots_cmd(ff, video, start, end, parts, out):
    """ffmpeg for a unit with several shots. parts: [(t0, t1, box)] in video seconds, inside [start, end].
    Each part is cropped to its box, scaled into the size of the largest box (black bars keep the shape),
    then the parts are joined."""
    sizes = [(float(b[2]) - float(b[0]), float(b[3]) - float(b[1])) for _, _, b in parts]
    W, H = (even(v) for v in max(sizes, key=lambda wh: wh[0] * wh[1]))
    n = len(parts)
    g = [f"[0:v]split={n}" + "".join(f"[i{k}]" for k in range(n))]
    for k, (t0, t1, b) in enumerate(parts):
        x1, y1, x2, y2 = (int(float(v)) for v in b)
        w, h = max(x2 - x1, 2), max(y2 - y1, 2)
        g.append(f"[i{k}]trim=start={t0 - start:.3f}:end={t1 - start:.3f},setpts=PTS-STARTPTS,"
                 f"crop=w='trunc(min({w},iw-{x1})/2)*2':h='trunc(min({h},ih-{y1})/2)*2':x={x1}:y={y1},"
                 f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
                 f"setsar=1[s{k}]")
    g.append("".join(f"[s{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0[out]")
    return [ff, "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", video,
            "-filter_complex", ";".join(g), "-map", "[out]", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
            "-crf", "18", out]


def cut_key(s2, e2, parts):
    """How a clip is cut: times and boxes. A different key on a later run means: cut it again."""
    return f"{s2:.3f}-{e2:.3f}|" + ";".join(f"{a:.3f}-{b:.3f}:" + ",".join(str(int(float(v))) for v in box)
                                           for a, b, box in parts)


def old_keys(path):
    if not os.path.exists(path):
        return {}
    return {(r["video"], r["lines"]): r.get("cut_key", "") for r in csv.DictReader(open(path, encoding="utf-8"))}


def plan_unit(shot_rows, answers, tracks):
    """All shot rows of one unit -> (manifest row, cut parts [(t0, t1, box)], clip start, clip end).
    No parts means no clip (status says why)."""
    kept, statuses, ans_seen = [], [], []
    for r in shot_rows:
        ans = answer_for(r, answers)
        ans_seen.append(ans[0] if isinstance(ans, tuple) else ans)
        r2, st = apply_answer(r, ans, tracks)
        if r2["track_id"] == "" and r2["x1"] == "" and not st.startswith("no_clip"):
            st = "no_clip_nobody_tracked"
        statuses.append(st)
        if not st.startswith("no_clip"):
            kept.append(r2)
    first = shot_rows[0]
    row = dict(first, status=statuses[0] if len(statuses) == 1 else
               (next((s for s in statuses if not s.startswith("no_clip")), statuses[0]) if kept else statuses[0]),
               check_answer=" ".join(a for a in ans_seen if a), n_shots=len(shot_rows),
               flags=" ".join(sorted({f for r in shot_rows for f in str(r.get("flags", "")).split()})),
               shots="; ".join(f"{r.get('shot_start', r['start'])}-{r.get('shot_end', r['end'])}:{st}"
                               for r, st in zip(shot_rows, statuses)) if len(shot_rows) > 1 else "",
               clip="", clip_start="", clip_end="", snapped="")
    if kept and "check_unsure" in statuses:            # any unsure shot -> the whole unit counts as unsure
        row["status"] = "check_unsure"
    if not kept:
        return row, [], None, None
    if len(kept) < len(shot_rows) and row["status"] == "ok":  # (unsure stays unsure)
        row["status"] = "ok_some_shots_left_out"
    s, e = float(first["start"]), float(first["end"])
    trk = lambda r: tracks.get(int(r["track_id"]), []) if r["track_id"] != "" else []
    s2, _, sn1 = snap(trk(kept[0]), s, e)
    _, e2, sn2 = snap(trk(kept[-1]), s, e)
    if e2 - s2 < MIN_LEN:
        s2, e2, sn1, sn2 = s, e, False, False
    s2, e2 = max(0.0, s2 - PAD_S), e2 + PAD_S
    parts = []
    for r in kept:
        a, b = span(r)
        a = s2 if r is shot_rows[0] else a          # the unit's own start/end take the snap and padding
        b = e2 if r is shot_rows[-1] else b
        parts.append((max(a, s2), min(b, e2), (r["x1"], r["y1"], r["x2"], r["y2"])))
    row.update(clip_start=f"{s2:.3f}", clip_end=f"{e2:.3f}", snapped="yes" if (sn1 or sn2) else "",
               track_id=kept[0]["track_id"], x1=kept[0]["x1"], y1=kept[0]["y1"], x2=kept[0]["x2"], y2=kept[0]["y2"])
    return row, parts, s2, e2


FIELDS = ["video", "lines", "signer", "target", "status", "clip", "clip_start", "clip_end", "start", "end",
          "snapped", "n_shots", "shots", "track_id", "x1", "y1", "x2", "y2", "flags", "check_answer", "cut_key"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default="data-bin/dyadasl/crops/crops_plan.csv")
    ap.add_argument("--tracks_dir", default="data-bin/dyadasl/crops/tracks")
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--out_dir", default="data-bin/dyadasl/clips")
    ap.add_argument("--ffmpeg")
    ap.add_argument("--dry_run", action="store_true", help="write clips.csv only, cut nothing")
    a = ap.parse_args()
    ff = find_ffmpeg(a.ffmpeg)
    if not ff and not a.dry_run:
        sys.exit("ffmpeg not found: pip install imageio-ffmpeg, or give --ffmpeg")
    answers = read_answers()
    plan = list(csv.DictReader(open(a.plan, encoding="utf-8")))
    units = {}
    for r in plan:
        units.setdefault((r["video"], r["lines"]), []).append(r)
    from collections import Counter
    tracks_cache, out_rows, recut = {}, [], 0
    before = old_keys(os.path.join(a.out_dir, "clips.csv"))
    import time
    videos = list(dict.fromkeys(v for v, _ in units))
    t0, done_units, cut_now = time.time(), 0, 0
    for (v, lines), shot_rows in units.items():
        if v not in tracks_cache:
            if tracks_cache:
                k = videos.index(v)
                el = time.time() - t0
                eta = el / k * (len(videos) - k)
                print(f"[{k}/{len(videos)} videos] {done_units}/{len(units)} units, cut {cut_now} new clips; "
                      f"{el / 60:.1f} min so far, about {eta / 60:.0f} min left", flush=True)
            p = os.path.join(a.tracks_dir, f"{v}.csv")
            tracks_cache = {v: cs.load_tracks(p) if os.path.exists(p) else {}}
        row, parts, s2, e2 = plan_unit(shot_rows, answers, tracks_cache[v])
        if parts:
            rel = os.path.join(v, clip_name(v, lines))
            row["clip"] = rel
            row["cut_key"] = cut_key(s2, e2, parts)
            out = os.path.join(a.out_dir, rel)
            if os.path.exists(out) and before.get((v, lines), row["cut_key"]) != row["cut_key"] and not a.dry_run:
                os.remove(out)
                recut += 1
            video = find_video(a.videos_dir, v)
            if not video:
                row["status"] = "no_clip_video_not_found"
                row["clip"] = ""
            elif not a.dry_run and not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                cmd = (cut_cmd(ff, video, s2, e2, parts[0][2], out + ".part.mp4") if len(parts) == 1 else
                       cut_shots_cmd(ff, video, s2, e2, parts, out + ".part.mp4"))
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode == 0:
                    os.replace(out + ".part.mp4", out)
                    cut_now += 1
                else:
                    row["status"] = "no_clip_ffmpeg_error"
                    row["clip"] = ""
                    print(f"{v} {lines}: ffmpeg error: {res.stderr.strip()[:200]}")
        out_rows.append(row)
        done_units += 1
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "clips.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    c = Counter(r["status"] for r in out_rows)
    print(f"{len(out_rows)} units: " + ", ".join(f"{k} {n}" for k, n in c.most_common())
          + f"; snapped {sum(r['snapped'] == 'yes' for r in out_rows)}"
          + f"; with several shots {sum(int(r['n_shots']) > 1 for r in out_rows)}; cut again (changed) {recut}")
    print(f"Wrote {os.path.join(a.out_dir, 'clips.csv')}" + (" (dry run, no clips cut)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
