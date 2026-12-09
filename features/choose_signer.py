"""Step 1b: for every unit, choose which tracked person is signing, and the crop box.

Idea: the signer is the person whose wrists move most during the unit. Wrist movement is measured
relative to the person's box height, so someone closer to the camera does not win just by being big.
These videos mostly cut between cameras (usually one person on screen), so track numbers restart at
each cut and are not used to tie a name to a person (first run on 3 videos, 2026-12-09).

Hard cases written to the `flags` column (and later checked by eye, plan C2):
  nobody            no person tracked during the unit
  unclear_signer    2+ people visible and the best two move about the same (margin < MARGIN)
  tracking_lost     the chosen person is seen in less than COVER of the unit's frames
  low_motion        the chosen person moves much less than this video's usual signer (< LOW x median):
                    likely a listener shot while the signer is off screen
  chosen_by_position  the hands could not decide (2+ people, margin < MARGIN), so the person closest to
                    where this signer was in NEARBY clear units (within NEAR s, also 2+ people visible) was
                    taken. Camera cuts and zooms move people, so only nearby units of the same kind of shot
                    are used; with none, the unit stays unclear_signer (user, 2026-12-09: options a + c).
                    Both kinds go to the crop check page.

Usage:
  python features/choose_signer.py --dataset dataset/dyadasl_v1.csv --tracks_dir tracks/ --out crops_plan.csv
"""
import argparse
import csv
import math
import os
from collections import Counter, defaultdict

MARGIN = 0.25       # (best - second) / best below this -> unclear_signer
COVER = 0.6         # share of the unit's sampled frames in which the chosen person is seen
MIN_SEEN = 0.3      # only people seen in at least this share of the unit can be chosen (unless nobody is):
                    # 1HLIHVfPiWE 82-83 picked a person seen in 2 frames and cut the signer's hand (crop check)
PAD = 0.15          # crop box padding, as a share of the box size on each side
LOW = 0.3           # low_motion: below this share of the video's median signer motion
NEAR = 30.0         # chosen_by_position: only clear units within this many seconds


def f(x):
    return float(x) if x not in ("", None) else None


def load_tracks(path):
    by_track = defaultdict(list)
    for r in csv.DictReader(open(path)):
        by_track[int(r["track_id"])].append({k: (f(v) if k != "track_id" else int(v)) for k, v in r.items()})
    for rows in by_track.values():
        rows.sort(key=lambda r: r["time"])
    return by_track


def wrist_motion(rows, min_conf=0.3):
    """Mean wrist speed in box-heights per second (both wrists summed), over consecutive frames."""
    total, dur = 0.0, 0.0
    for a, b in zip(rows, rows[1:]):
        dt = b["time"] - a["time"]
        if dt <= 0 or dt > 1.0:
            continue
        h = max((a["y2"] - a["y1"] + b["y2"] - b["y1"]) / 2, 1.0)
        for w in ("lw", "rw"):
            if (a[f"{w}_c"] or 0) >= min_conf and (b[f"{w}_c"] or 0) >= min_conf:
                total += math.hypot(b[f"{w}_x"] - a[f"{w}_x"], b[f"{w}_y"] - a[f"{w}_y"]) / h
        dur += dt
    return total / dur if dur else 0.0


def unit_box(inside):
    x1, y1 = min(r["x1"] for r in inside), min(r["y1"] for r in inside)
    x2, y2 = max(r["x2"] for r in inside), max(r["y2"] for r in inside)
    pw, ph = (x2 - x1) * PAD, (y2 - y1) * PAD
    return tuple(round(v, 1) for v in (max(0.0, x1 - pw), max(0.0, y1 - ph), x2 + pw, y2 + ph))


def centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def candidates(tracks, start, end):
    """{track_id: box} of the people that could be chosen for this unit (same MIN_SEEN rule as choose)."""
    frames = {r["time"] for rows in tracks.values() for r in rows if start <= r["time"] <= end}
    out = {}
    for tid, rows in tracks.items():
        inside = [r for r in rows if start <= r["time"] <= end]
        if len(inside) >= 2:
            out[tid] = (len(inside), unit_box(inside))
    seen = {t: b for t, (n, b) in out.items() if n >= MIN_SEEN * max(len(frames), 1)}
    return seen or {t: b for t, (n, b) in out.items()}


def choose(tracks, start, end):
    """-> (track_id or None, margin, coverage, box, motion, n_people) for one unit."""
    frames = {r["time"] for rows in tracks.values() for r in rows if start <= r["time"] <= end}
    scores = {}
    for tid, rows in tracks.items():
        inside = [r for r in rows if start <= r["time"] <= end]
        if len(inside) >= 2:
            scores[tid] = (wrist_motion(inside), inside)
    if not scores:
        return None, 0.0, 0.0, None, 0.0, 0
    seen = {t: v for t, v in scores.items() if len(v[1]) >= MIN_SEEN * max(len(frames), 1)}
    n_people = len(scores)
    scores = seen or scores
    ranked = sorted(scores.items(), key=lambda kv: -kv[1][0])
    best_id, (best, inside) = ranked[0]
    second = ranked[1][1][0] if len(ranked) > 1 else 0.0
    margin = (best - second) / best if best > 0 else 0.0
    cover = len(inside) / max(len(frames), 1)
    return best_id, round(margin, 3), round(cover, 3), unit_box(inside), round(best, 3), n_people


def plan_video(units, tracks):
    """units: dataset rows of one video -> plan rows with track, box and flags."""
    out = []
    for u in units:
        tid, margin, cover, box, motion, n = choose(tracks, float(u["start"]), float(u["end"]))
        flags = []
        if tid is None:
            flags.append("nobody")
        else:
            if n >= 2 and margin < MARGIN:
                flags.append("unclear_signer")
            if cover < COVER:
                flags.append("tracking_lost")
        out.append(dict(video=u["video"], lines=u["lines"], signer=u["signer"], start=u["start"], end=u["end"],
                        target=u.get("target", ""), track_id=tid if tid is not None else "", margin=margin,
                        coverage=cover, motion=motion, n_people=n, x1=box[0] if box else "", y1=box[1] if box else "",
                        x2=box[2] if box else "", y2=box[3] if box else "", flags=flags))
    # hands could not decide -> the person closest to where this signer usually is (clear units only)
    clear = [r for r in out if r["track_id"] != "" and not r["flags"] and r["n_people"] >= 2]
    for r, u in zip(out, units):
        if "unclear_signer" not in r["flags"]:
            continue
        mid = (float(r["start"]) + float(r["end"])) / 2
        near = [centre((c["x1"], c["y1"], c["x2"], c["y2"])) for c in clear if c["signer"] == r["signer"]
                and abs((float(c["start"]) + float(c["end"])) / 2 - mid) <= NEAR]
        if near:
            ux = sorted(c[0] for c in near)[len(near) // 2]
            uy = sorted(c[1] for c in near)[len(near) // 2]
            cand = candidates(tracks, float(u["start"]), float(u["end"]))
            tid = min(cand, key=lambda t: math.hypot(centre(cand[t])[0] - ux, centre(cand[t])[1] - uy))
            r["track_id"] = tid
            r["x1"], r["y1"], r["x2"], r["y2"] = cand[tid]
            r["flags"] = [f for f in r["flags"] if f != "unclear_signer"] + ["chosen_by_position"]
    ms = sorted(r["motion"] for r in out if r["track_id"] != "")
    median = ms[len(ms) // 2] if ms else 0.0
    for r in out:
        if r["track_id"] != "" and median > 0 and r["motion"] < LOW * median:
            r["flags"].append("low_motion")
        r["flags"] = " ".join(r["flags"])
    return out


FIELDS = ["video", "lines", "signer", "start", "end", "target", "track_id", "margin", "coverage", "motion", "n_people",
          "x1", "y1", "x2", "y2", "flags"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.csv")
    ap.add_argument("--tracks_dir", default="tracks")
    ap.add_argument("--out", default="crops_plan.csv")
    a = ap.parse_args()
    units = defaultdict(list)
    for r in csv.DictReader(open(a.dataset, encoding="utf-8")):
        units[r["video"]].append(r)
    rows, missing = [], []
    for v in sorted(units):
        p = os.path.join(a.tracks_dir, f"{v}.csv")
        if not os.path.exists(p):
            missing.append(v)
            continue
        rows += plan_video(units[v], load_tracks(p))
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    c = Counter(fl for r in rows for fl in r["flags"].split())
    print(f"{len(rows)} units planned; hard cases: " + (", ".join(f"{k} {n}" for k, n in c.most_common()) or "none"))
    if missing:
        print(f"no tracks yet for {len(missing)} videos (run track_people.py): {' '.join(missing[:10])}"
              + (" ..." if len(missing) > 10 else ""))
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
