"""Data lists with causal history, from the frozen dataset (plan §1, causality rule).

For every translation target (target = yes) this writes one JSON line with the unit and the earlier
turns it may remember. A turn enters memory only if it ENDED BEFORE THE CURRENT TURN STARTED, so a turn
that overlaps the current one (e.g. a partner's back-channel during it) is never in memory.
Each memory entry: turn_id, signer, rel (self / partner), dist (1 = the turn just before), start, end,
and the unit ids it consists of. Memory-only videos and non-target units appear only as memory.
All earlier turns are listed; the model applies its own bank cap.

Usage:  python data/build_lists.py --dataset dataset/dyadasl_v1.csv --out_dir lists/
Writes  lists/dyadasl_v1_{train,valid,test}.jsonl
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


def history_for(unit, turns):
    """Earlier turns that ended before the current turn started, nearest first."""
    cur = next(t for t in turns if t["turn_id"] == unit["turn_id"])
    past = [t for t in turns if t["turn_id"] != cur["turn_id"] and t["end"] < cur["start"]]
    past.sort(key=lambda t: t["end"], reverse=True)
    return [dict(turn_id=t["turn_id"], signer=t["signer"], rel="self" if t["signer"] == unit["signer"] else "partner",
                 dist=i + 1, start=t["start"], end=t["end"], units=t["units"]) for i, t in enumerate(past)]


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
                history=history_for(u, turns)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.csv")
    ap.add_argument("--out_dir", default="lists")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.dataset, encoding="utf-8")))
    name = os.path.splitext(os.path.basename(a.dataset))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    for split, ex in sorted(build(rows).items()):
        p = os.path.join(a.out_dir, f"{name}_{split}.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for e in ex:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        h = [len(e["history"]) for e in ex]
        print(f"{split}: {len(ex)} targets, earlier turns per target: median {sorted(h)[len(h) // 2]}, max {max(h)}")


if __name__ == "__main__":
    main()
