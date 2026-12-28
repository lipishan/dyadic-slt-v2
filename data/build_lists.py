"""Data lists with causal history, from the frozen dataset (plan §1, causality rule).

For every translation target (target = yes) this writes one JSON line with the unit and the earlier
turns it may remember. A turn enters memory only if it had ENDED WHEN THE CURRENT TURN STARTED (end <= start), so a
turn that overlaps the current one (e.g. a partner's back-channel during it) is never in memory. A turn that ends
exactly when the current one starts IS finished and is in memory (fixed 2026-12-28; before, end < start left out the
partner's previous turn wherever the annotation places turns end to end).
Each memory entry: turn_id, signer, rel (self / partner), dist (1 = the turn just before), start, end,
and the unit ids it consists of. Memory-only videos and non-target units appear only as memory.
All earlier turns are listed; the model applies its own bank cap.

With --clips (clips/clips.csv from features/cut_clips.py; user, 2026-12-10):
  no clip (not visible, static image, nobody)  -> not a target, and left out of memory (nothing to see)
  crop check "unsure"                          -> left out completely (the box may be on the wrong person,
                                                  which would put misleading signing into memory)
  no row in clips.csv (not cut yet)            -> treated as no clip, and counted in the summary
  listed in decisions/left_out_units.csv    -> left out completely (a left-out shot had signing we
                                                  cannot see; user 2026-12-10: too risky for memory too)

Usage:  python data/build_lists.py --dataset dataset/dyadasl_v1.1.csv --clips clips/clips.csv --out_dir lists/
Writes  lists/dyadasl_v1_{train,valid,test}.jsonl
        lists/dyadasl_v1_units.csv   every kept unit (id, video, split, signer, start, end, target, text): the English
                                     of memory entries for the gold-text oracle, and unit times for long-unit windows
"""
import argparse
import csv
import json
import os
from collections import defaultdict


def unit_id(video, lines):
    """Same id as the clip file name without .mp4 (features/cut_clips.py)."""
    return f"{video}__{lines.replace(' ', '_')}"


def turns_of(units):
    """units of one video -> [turn dicts] in time order (a turn = units sharing turn_id)."""
    by = defaultdict(list)
    for u in units:
        by[u["turn_id"]].append(u)
    turns = []
    for tid, us in by.items():
        us.sort(key=lambda u: float(u["start"]))
        turns.append(dict(turn_id=tid, signer=us[0]["signer"], start=min(float(u["start"]) for u in us),
                          end=max(float(u["end"]) for u in us), units=[unit_id(u["video"], u["lines"]) for u in us]))
    turns.sort(key=lambda t: (t["start"], t["end"]))
    return turns


def history_for(unit, turns, units=()):
    """Memory of one target, nearest first (user, 2026-12-11):
    - dist 0: earlier units of the CURRENT turn by the same signer that ended before this unit starts
      (one entry, rel self, same_turn true); a partner's back-channel inside the turn is not used;
    - dist 1..: earlier turns that had ended when the current turn started: end <= start, as in build_corpus_lists.py
      (overlapping turns stay out)."""
    cur = next(t for t in turns if t["turn_id"] == unit["turn_id"])
    past = [t for t in turns if t["turn_id"] != cur["turn_id"] and t["end"] <= cur["start"]]
    past.sort(key=lambda t: t["end"], reverse=True)
    out = [dict(turn_id=t["turn_id"], signer=t["signer"], rel="self" if t["signer"] == unit["signer"] else "partner",
                dist=i + 1, start=t["start"], end=t["end"], units=t["units"], same_turn=False)
           for i, t in enumerate(past)]
    same = sorted((u for u in units if u["turn_id"] == unit["turn_id"] and u["signer"] == unit["signer"]
                   and u is not unit and float(u["end"]) <= float(unit["start"])), key=lambda u: float(u["start"]))
    if same:
        out.insert(0, dict(turn_id=unit["turn_id"], signer=unit["signer"], rel="self", dist=0,
                           start=float(same[0]["start"]), end=max(float(u["end"]) for u in same),
                           units=[unit_id(u["video"], u["lines"]) for u in same], same_turn=True))
    return out


def read_clips(path):
    """clips.csv -> {(video, lines): status}"""
    return {(r["video"], r["lines"]): r["status"] for r in csv.DictReader(open(path, encoding="utf-8"))}


MEMORY_ONLY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "decisions", "left_out_units.csv")


def read_memory_only(path=MEMORY_ONLY):
    return {(r["video"], r["lines"]) for r in csv.DictReader(open(path, encoding="utf-8"))} if os.path.exists(path) else set()


def apply_clips(rows, clips, memory_only=frozenset()):
    """Drop units without a clip; unsure crops and listed units become memory only. -> (rows, counts)"""
    out, n = [], defaultdict(int)
    for r in rows:
        st = clips.get((r["video"], r["lines"]))
        if st is None or st.startswith("no_clip"):
            n["no row in clips.csv" if st is None else "no clip"] += 1
            n[f"targets lost ({r['split']})"] += r["target"] == "yes"
            continue
        if st == "check_unsure" or (r["video"], r["lines"]) in memory_only:
            n["unsure crop -> left out" if st == "check_unsure" else "hidden signing -> left out"] += 1
            n[f"targets lost ({r['split']})"] += r["target"] == "yes"
            continue
        out.append(r)
    return out, dict(n)


def build(rows):
    """dataset rows -> {split: [examples]}"""
    vids = defaultdict(list)
    for r in rows:
        vids[r["video"]].append(r)
    out = defaultdict(list)
    for v, us in sorted(vids.items()):
        turns = turns_of(us)
        for u in sorted(us, key=lambda u: float(u["start"])):
            if u["target"] != "yes":
                continue
            out[u["split"]].append(dict(
                id=unit_id(v, u["lines"]), video=v, lines=u["lines"], signer=u["signer"], turn_id=u["turn_id"],
                start=float(u["start"]), end=float(u["end"]), text=u["text"], confidence=u["confidence"],
                history=history_for(u, turns, us)))
    return out


UNIT_FIELDS = ["id", "video", "split", "signer", "turn_id", "start", "end", "target", "text"]


def write_units(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=UNIT_FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["video"], float(r["start"]))):
            w.writerow(dict(id=unit_id(r["video"], r["lines"]), video=r["video"], split=r["split"], signer=r["signer"],
                            turn_id=r["turn_id"], start=r["start"], end=r["end"], target=r["target"], text=r["text"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv")
    ap.add_argument("--out_dir", default="data-bin/dyadasl/lists")
    ap.add_argument("--clips", default="data-bin/dyadasl/clips/clips.csv", help="clips/clips.csv: leave out units without a clip, unsure crops -> memory only")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.dataset, encoding="utf-8")))
    if a.clips:
        if not os.path.exists(a.clips):
            raise SystemExit(f"{a.clips} not found: cut the clips first (features/cut_clips.py), or give --clips")
        rows, n = apply_clips(rows, read_clips(a.clips), read_memory_only())
        print("clips: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
    name = os.path.splitext(os.path.basename(a.dataset))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    write_units(rows, os.path.join(a.out_dir, f"{name}_units.csv"))
    for split, ex in sorted(build(rows).items()):
        p = os.path.join(a.out_dir, f"{name}_{split}.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for e in ex:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        h = [len(e["history"]) for e in ex]
        print(f"{split}: {len(ex)} targets, earlier turns per target: median {sorted(h)[len(h) // 2]}, max {max(h)}")


if __name__ == "__main__":
    main()
