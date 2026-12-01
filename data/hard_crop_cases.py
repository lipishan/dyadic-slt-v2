#!/usr/bin/env python3
"""List the units where cropping the active signer is hard, for manual checking.

Case 1  several_people_label: the signer is a group label ("Lorne and Emily", "ALL",
        "Alex; Maor Ben Zeev"). There is no single person to crop.
Case 2  simultaneous_signing: two different people sign at the same time for at least
        --min_overlap seconds, and neither unit is a likely back-channel. The motion check
        alone may pick the wrong person.

  python data/hard_crop_cases.py --turns merged/turns_merged.csv --out review/hard_crop_cases.csv

One row per unit (case 1) or per pair of units (case 2), with times and a YouTube link that
jumps to the start of the problem.
"""
import argparse
import csv
import os
import re
from collections import defaultdict

SEVERAL = re.compile(r"\b(and|all|both)\b|[;/&+]", re.I)
FIELDS = ["video", "case", "lines", "signers", "start", "end", "overlap_s", "link", "text"]


def link(video, t):
    return f"https://www.youtube.com/watch?v={video}&t={max(0, int(float(t)))}s"


def find_cases(turns, min_overlap=1.0):
    out = []
    by = defaultdict(list)
    for r in turns:
        by[r["video"]].append(r)
        if SEVERAL.search(r["signer"] or ""):
            out.append(dict(video=r["video"], case="several_people_label", lines=r["lines"],
                            signers=r["signer"], start=r["start"], end=r["end"], overlap_s="",
                            link=link(r["video"], r["start"]), text=r["text"][:120]))
    for v, rs in by.items():
        rs = sorted(rs, key=lambda r: float(r["start"]))
        for i, a in enumerate(rs):
            for b in rs[i + 1:i + 8]:
                if b["signer"] == a["signer"] or SEVERAL.search(a["signer"] + b["signer"]):
                    continue
                s, e = max(float(a["start"]), float(b["start"])), min(float(a["end"]), float(b["end"]))
                if (e - s >= min_overlap and a["likely_backchannel"] != "True"
                        and b["likely_backchannel"] != "True"):
                    out.append(dict(video=v, case="simultaneous_signing",
                                    lines=f"{a['lines']} + {b['lines']}",
                                    signers=f"{a['signer']} + {b['signer']}", start=round(s, 2),
                                    end=round(e, 2), overlap_s=round(e - s, 2), link=link(v, s),
                                    text=(a["text"][:55] + " | " + b["text"][:55])))
    return sorted(out, key=lambda x: (x["video"], float(x["start"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", required=True)
    ap.add_argument("--out", default="review/hard_crop_cases.csv")
    ap.add_argument("--min_overlap", type=float, default=1.0)
    a = ap.parse_args()
    with open(a.turns, newline="", encoding="utf-8") as f:
        rows = find_cases(list(csv.DictReader(f)), a.min_overlap)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    n1 = sum(r["case"] == "several_people_label" for r in rows)
    n2 = len(rows) - n1
    print(f"several-people labels: {n1} units; simultaneous signing: {n2} pairs; "
          f"videos involved: {len({r['video'] for r in rows})}. Wrote {a.out}")


if __name__ == "__main__":
    main()
