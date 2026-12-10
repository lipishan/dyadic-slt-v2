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
  box_too_big       the box is much bigger than the chosen person's box in a single frame (> BIG x the median
                    frame box): usually a camera cut that was not found, as in 31FNb7MTR34 13 (crop check).

Camera cuts inside a unit (user, 2026-12-10): one box cannot fit a close-up and a wide shot, so each unit is
split into SHOTS and every shot gets its own signer choice and box (one plan row per shot). A cut is placed
between two sampled frames when (1) no person number carries over AND (2) no box of the new frame sits where
a box of the old frame was (overlap IoU > SAME_PLACE). Rule (2) stops a cut when the tracker only renumbers
someone who did not move. Pieces shorter than MIN_SHOT s are joined to a neighbour.
A second kind of cut: the NUMBER of people on screen changes and stays changed for at least MIN_SHOT s
(e.g. one person full screen -> a split screen with two). The Daily Moth videos switch like this often, partly
with sliding animations, and the tracker can hand a person's number to someone else (31FNb7MTR34 at 145.6 s:
Troy's number went to the interviewer), so rule (1)+(2) alone misses it. Short changes are smoothed out first.

Edge trim (user, 2026-12-10, measured on 16 cases with features/edge_trim.py): when the camera cuts within
EDGE s of a unit's end and another signer's unit starts within EDGE_SLACK s of that cut, the unit ends at the cut
(mirror at the start). In 12 of 16 checked cases the signer stopped/started within milliseconds of the cut, which
the clip padding (cut_clips.PAD_S) covers. Two or more cuts near that edge (camera going back and forth) -> no
trim, flag edge_back_and_forth. The annotated times stay in ann_start / ann_end.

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
SAME_PLACE = 0.5    # a new box overlapping an old box by more than this (IoU) means: same shot
MIN_SHOT = 1.0      # seconds; shorter pieces are joined to a neighbour
EDGE = 2.5          # edge trim: cuts this close to a unit edge (largest checked trim was 2.4 s, all fine)
EDGE_SLACK = 1.0    # the neighbouring turn of another signer must start/end this close to the cut
MIN_LEFT = 0.5      # never trim a unit below this length
BIG = 2.5           # box_too_big: unpadded box area above this x the median single-frame box area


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


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def find_cuts(tracks):
    """Camera cut times of one video (see the top of this file)."""
    frames = defaultdict(dict)
    for tid, rows in tracks.items():
        for r in rows:
            frames[r["time"]][tid] = (r["x1"], r["y1"], r["x2"], r["y2"])
    times = sorted(frames)
    cuts = []
    for ta, tb in zip(times, times[1:]):
        a, b = frames[ta], frames[tb]
        if set(a) & set(b):
            continue
        if any(iou(x, y) > SAME_PLACE for x in a.values() for y in b.values()):
            continue
        cuts.append(round((ta + tb) / 2, 3))
    return sorted(set(cuts) | set(count_changes(times, frames)))


def count_changes(times, frames):
    """Times where the number of people on screen changes and stays changed (runs < MIN_SHOT smoothed out)."""
    runs = []                                    # [count, first time, last time]
    for t in times:
        n = len(frames[t])
        if runs and runs[-1][0] == n:
            runs[-1][2] = t
        else:
            runs.append([n, t, t])
    while len(runs) > 1:
        lens = [(r[2] - r[1]) if k == len(runs) - 1 else (runs[k + 1][1] - r[1]) for k, r in enumerate(runs)]
        k = min(range(len(runs)), key=lens.__getitem__)
        if lens[k] >= MIN_SHOT:
            break
        left = runs[k - 1] if k > 0 else None
        right = runs[k + 1] if k + 1 < len(runs) else None
        if left and right and left[0] == right[0]:          # 2,1,2 -> one run of 2
            left[2] = right[2]
            del runs[k:k + 2]
        elif left and (not right or lens[k - 1] >= (lens[k + 1] if right else 0)):
            left[2] = runs[k][2]
            del runs[k]
        else:
            right[1] = runs[k][1]
            del runs[k]
    return [round((a[2] + b[1]) / 2, 3) for a, b in zip(runs, runs[1:]) if a[0] != b[0]]


def shots(start, end, cuts):
    """[(a, b), ...] pieces of [start, end] between cuts; pieces shorter than MIN_SHOT are joined."""
    bounds = [start] + [c for c in cuts if start < c < end] + [end]
    while len(bounds) > 2:
        lens = [b - a for a, b in zip(bounds, bounds[1:])]
        k = min(range(len(lens)), key=lens.__getitem__)
        if lens[k] >= MIN_SHOT:
            break
        # drop the boundary that joins the short piece to its shorter neighbour
        if k == 0:
            del bounds[1]
        elif k == len(lens) - 1:
            del bounds[-2]
        else:
            del bounds[k if lens[k - 1] <= lens[k + 1] else k + 1]
    return list(zip(bounds, bounds[1:]))


def edge_trim(u, units, cuts):
    """-> (start, end, trims, flags) for one unit; trims like ['start 0.94']. See the top of this file."""
    s, e = float(u["start"]), float(u["end"])
    others = [o for o in units if o["signer"] != u["signer"]]
    trims, flags = [], []
    new_s, new_e = s, e
    for side in ("start", "end"):
        near = [c for c in cuts if s < c < e and (c <= s + EDGE if side == "start" else c >= e - EDGE)]
        key = "end" if side == "start" else "start"           # the neighbour ends (start side) / starts (end side)
        match = [c for c in near if any(abs(float(o[key]) - c) <= EDGE_SLACK for o in others)]
        if not match:
            continue
        if len(near) > 1:
            flags.append("edge_back_and_forth")
            continue
        if side == "start":
            new_s = match[0]
        else:
            new_e = match[0]
        trims.append(f"{side} {abs(match[0] - (s if side == 'start' else e)):.2f}")
    if new_e - new_s < MIN_LEFT:
        return s, e, [], flags
    return round(new_s, 3), round(new_e, 3), trims, sorted(set(flags))


def too_big(rows, box):
    """True if the (padded) box is much bigger than the person's usual single-frame box."""
    areas = sorted((r["x2"] - r["x1"]) * (r["y2"] - r["y1"]) for r in rows)
    if not areas or areas[len(areas) // 2] <= 0:
        return False
    raw = (box[2] - box[0]) * (box[3] - box[1]) / (1 + 2 * PAD) ** 2
    return raw > BIG * areas[len(areas) // 2]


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
    """units: dataset rows of one video -> plan rows (one per shot) with track, box and flags."""
    out, cuts = [], find_cuts(tracks)
    for u in units:
        ts, te, trims, eflags = edge_trim(u, units, cuts)
        pieces = shots(ts, te, cuts)
        for k, (a, b) in enumerate(pieces, 1):
            tid, margin, cover, box, motion, n = choose(tracks, a, b)
            flags = list(eflags)
            if tid is None:
                flags.append("nobody")
            else:
                if n >= 2 and margin < MARGIN:
                    flags.append("unclear_signer")
                if cover < COVER:
                    flags.append("tracking_lost")
                if too_big([r for r in tracks[tid] if a <= r["time"] <= b], box):
                    flags.append("box_too_big")
            out.append(dict(video=u["video"], lines=u["lines"], signer=u["signer"], start=ts, end=te,
                            ann_start=u["start"], ann_end=u["end"], trim=" ".join(trims),
                            shot=k, n_shots=len(pieces), shot_start=round(a, 3), shot_end=round(b, 3),
                            target=u.get("target", ""), track_id=tid if tid is not None else "", margin=margin,
                            coverage=cover, motion=motion, n_people=n, x1=box[0] if box else "",
                            y1=box[1] if box else "", x2=box[2] if box else "", y2=box[3] if box else "",
                            flags=flags))
    # hands could not decide -> the person closest to where this signer usually is (clear units only)
    clear = [r for r in out if r["track_id"] != "" and not r["flags"] and r["n_people"] >= 2]
    for r in out:
        if "unclear_signer" not in r["flags"]:
            continue
        mid = (r["shot_start"] + r["shot_end"]) / 2
        near = [centre((c["x1"], c["y1"], c["x2"], c["y2"])) for c in clear if c["signer"] == r["signer"]
                and abs((c["shot_start"] + c["shot_end"]) / 2 - mid) <= NEAR]
        if near:
            ux = sorted(c[0] for c in near)[len(near) // 2]
            uy = sorted(c[1] for c in near)[len(near) // 2]
            cand = candidates(tracks, r["shot_start"], r["shot_end"])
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


FIELDS = ["video", "lines", "signer", "start", "end", "ann_start", "ann_end", "trim", "shot", "n_shots", "shot_start", "shot_end", "target", "track_id", "margin", "coverage", "motion", "n_people",
          "x1", "y1", "x2", "y2", "flags"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv")
    ap.add_argument("--tracks_dir", default="data-bin/dyadasl/crops/tracks")
    ap.add_argument("--out", default="data-bin/dyadasl/crops/crops_plan.csv")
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
    n_units = len({(r["video"], r["lines"]) for r in rows})
    n_cut = len({(r["video"], r["lines"]) for r in rows if r["n_shots"] > 1})
    n_trim = len({(r["video"], r["lines"]) for r in rows if r["trim"]})
    print(f"{n_units} units planned, {n_trim} trimmed at an edge, {n_cut} with a camera cut ({len(rows)} shots); "
          "hard shots: " + (", ".join(f"{k} {n}" for k, n in c.most_common()) or "none"))
    if missing:
        print(f"no tracks yet for {len(missing)} videos (run track_people.py): {' '.join(missing[:10])}"
              + (" ..." if len(missing) > 10 else ""))
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
