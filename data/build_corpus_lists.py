"""Training lists for OpenASL (stage 2, self-memory) and YouTube-ASL (stage 1, no memory), in the same format as the
DyadASL lists (data/build_lists.py), so one loader serves all three.

Input: one caption table (TSV or CSV) with a clip id, a YouTube video id, start, end and English. Column names are
arguments (defaults = OpenASL's openasl-v1.0.tsv: vid, yid, start, end, raw-text, split).

  --history self   (OpenASL) each target remembers the earlier sentences of the same video that ENDED BEFORE it
                   starts; one entry per sentence (rel self, dist 1 = the sentence just before). Monologue: all self.
  --history none   (YouTube-ASL) no history.
  --spans          (YouTube-ASL, decision 2026-12-12; tanzer2024youtubesl25) also write {name}_train_mixed.jsonl: all
                   single captions + an equal number of multi-caption spans (2..--span_max consecutive captions of one
                   video, gaps <= --span_gap s, <= --span_seconds long). A span's target = its captions joined in time
                   (parts), its English = the captions' English joined.
  no split column  -> videos are split by --valid_fraction (whole videos, seeded).
  --exclude_videos files with one YouTube id per line (e.g. our dyadic videos; OpenASL valid/test) -> dropped.
  --min_wps/--max_wps optional speed filter (words per second).

Writes  OUT/{name}_{split}.jsonl, OUT/{name}_units.csv (id, video, split, start, end, text)
Usage
  python data/build_corpus_lists.py --name openasl --table /OpenASL/openasl-v1.0.tsv --history self \
      --exclude_videos decisions/dyadic_videos.txt --out_dir data-bin/openasl/lists
  python data/build_corpus_lists.py --name ytasl --table captions.csv --id_col clip --video_col video \
      --text_col text --split_col "" --history none --spans --out_dir data-bin/ytasl/lists
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

SPLITS = {"train": "train", "dev": "valid", "valid": "valid", "val": "valid", "validation": "valid", "test": "test"}


def seconds(t):
    """'12.5' or 'HH:MM:SS(.mmm)' -> seconds."""
    t = str(t).strip()
    if ":" not in t:
        return float(t)
    s = 0.0
    for p in t.split(":"):
        s = s * 60 + float(p)
    return s


def read_table(path, a):
    delim = "\t" if path.endswith((".tsv", ".txt")) else ","
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter=delim))
    need = [c for c in (a.id_col, a.video_col, a.start_col, a.end_col, a.text_col, a.split_col) if c]
    missing = [c for c in need if c not in rows[0]]
    if missing:
        raise SystemExit(f"columns {missing} not in {path}; columns are {list(rows[0])}")
    return [dict(id=r[a.id_col], video=r[a.video_col], start=seconds(r[a.start_col]), end=seconds(r[a.end_col]),
                 text=r[a.text_col].strip(), split=r[a.split_col].strip().lower() if a.split_col else "")
            for r in rows]


def assign_splits(units, valid_fraction, seed):
    vids = sorted({u["video"] for u in units})
    rng = random.Random(seed)
    rng.shuffle(vids)
    valid = set(vids[:max(1, round(valid_fraction * len(vids)))]) if valid_fraction > 0 else set()
    for u in units:
        u["split"] = "valid" if u["video"] in valid else "train"


def self_history(units):
    """units of one video, in time order -> {id: [entries, nearest first]} (causal: ended before the start)."""
    out = {}
    for u in units:
        earlier = [e for e in units if e["end"] <= u["start"] and e["id"] != u["id"]]
        earlier.sort(key=lambda e: e["end"], reverse=True)
        out[u["id"]] = [dict(units=[e["id"]], rel="self", dist=k, same_turn=False, start=e["start"], end=e["end"])
                        for k, e in enumerate(earlier, 1)]
    return out


def make_spans(units, span_max, span_gap, span_seconds, n_wanted, seed):
    """Random multi-caption spans (2..span_max consecutive captions of one video). -> list of items"""
    rng = random.Random(seed)
    by = defaultdict(list)
    for u in units:
        by[u["video"]].append(u)
    cands = []
    for us in by.values():
        us.sort(key=lambda u: u["start"])
        for i in range(len(us)):
            for k in range(2, span_max + 1):
                part = us[i:i + k]
                if len(part) < k or any(b["start"] - a["end"] > span_gap for a, b in zip(part, part[1:])):
                    break
                if part[-1]["end"] - part[0]["start"] > span_seconds:
                    break
                cands.append(part)
    rng.shuffle(cands)
    out = []
    for part in cands[:n_wanted]:
        out.append(dict(id="+".join(p["id"] for p in part), video=part[0]["video"], parts=[p["id"] for p in part],
                        start=part[0]["start"], end=part[-1]["end"], text=" ".join(p["text"] for p in part),
                        history=[]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--id_col", default="vid")
    ap.add_argument("--video_col", default="yid")
    ap.add_argument("--start_col", default="start")
    ap.add_argument("--end_col", default="end")
    ap.add_argument("--text_col", default="raw-text")
    ap.add_argument("--split_col", default="split", help='"" = no split column: split by --valid_fraction')
    ap.add_argument("--valid_fraction", type=float, default=0.01)
    ap.add_argument("--history", choices=["self", "none"], default="self")
    ap.add_argument("--exclude_videos", nargs="*", default=[])
    ap.add_argument("--min_wps", type=float, default=None)
    ap.add_argument("--max_wps", type=float, default=None)
    ap.add_argument("--spans", action="store_true")
    ap.add_argument("--span_max", type=int, default=4)
    ap.add_argument("--span_gap", type=float, default=1.0)
    ap.add_argument("--span_seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    units = read_table(a.table, a)
    n = defaultdict(int)
    n["captions"] = len(units)
    excl = set()
    for f in a.exclude_videos:
        excl |= {l.strip() for l in open(f, encoding="utf-8") if l.strip()}
    keep = []
    for u in units:
        dur = max(u["end"] - u["start"], 1e-3)
        wps = len(u["text"].split()) / dur
        if u["video"] in excl:
            n["excluded video"] += 1
        elif not u["text"]:
            n["empty text"] += 1
        elif (a.min_wps and wps < a.min_wps) or (a.max_wps and wps > a.max_wps):
            n["speed filter"] += 1
        else:
            keep.append(u)
    units = keep
    if a.split_col:
        for u in units:
            u["split"] = SPLITS.get(u["split"], u["split"])
    else:
        assign_splits(units, a.valid_fraction, a.seed)
    by = defaultdict(list)
    for u in units:
        by[u["video"]].append(u)
    hist = {}
    if a.history == "self":
        for i, us in enumerate(by.values(), 1):
            us.sort(key=lambda u: u["start"])
            hist.update(self_history(us))
            if i % 500 == 0:
                print(f"  history: {i}/{len(by)} videos", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, f"{a.name}_units.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "video", "split", "start", "end", "text"])
        w.writeheader()
        for u in sorted(units, key=lambda u: (u["video"], u["start"])):
            w.writerow({k: u[k] for k in w.fieldnames})
    splits = defaultdict(list)
    for u in sorted(units, key=lambda u: (u["video"], u["start"])):
        splits[u["split"]].append(dict(id=u["id"], video=u["video"], start=u["start"], end=u["end"], text=u["text"],
                                       history=hist.get(u["id"], [])))
    if a.spans:
        train = [u for u in units if u["split"] == "train"]
        spans = make_spans(train, a.span_max, a.span_gap, a.span_seconds, len(splits["train"]), a.seed)
        splits["train_mixed"] = splits["train"] + spans
        random.Random(a.seed).shuffle(splits["train_mixed"])
        n["spans"] = len(spans)
    for split, items in sorted(splits.items()):
        with open(os.path.join(a.out_dir, f"{a.name}_{split}.jsonl"), "w", encoding="utf-8") as f:
            for e in items:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        h = sorted(len(e["history"]) for e in items)
        print(f"{split}: {len(items)} targets, {len({e['video'] for e in items})} videos"
              + (f", earlier sentences per target: median {h[len(h) // 2]}, max {h[-1]}" if a.history == "self" else ""))
    print("; ".join(f"{k} {v}" for k, v in n.items()))


if __name__ == "__main__":
    sys.exit(main())
