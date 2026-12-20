"""Pre-flight check of the dyadic stage-3 data (CLAUDE.md rule 18, data parts 1, 2 and 5). Reads only lists and
streams.csv (no feature files are opened), so it takes seconds; the GPU parts (bf16, memory check) are done with
train.py --check_memory.

  1 leakage       no dyadic video (any split) in the YouTube-ASL or OpenASL lists used by stages 1-2
  2 missing data  per split: targets, without a stream file, over --max_seconds (training only; test is scored with
                  windows), usable. Memory: earlier units without a stream file (the loader skips them silently) and
                  memory entries left with no unit at all.
  3 frame check   stream frames vs the CLIP's duration (clip_start/clip_end in clips.csv; clips are snapped to hand
                  movement and trimmed, so they differ from the annotation times) x --fps: far from --fps means a clip and
                  its features do not match. Units missing from clips.csv fall back to the annotation times.
  4 memory size   memory frames per target (median / 95% / max) and the heaviest targets (for the GPU check)
  5 paths         the files in configs/data_dyadic.yaml exist

  python data/check_dyadic_ready.py
  python data/check_dyadic_ready.py --other_lists data-bin/ytasl/lists_clean data-bin/openasl/lists --max_seconds 60
Exit code 1 if leakage is found, a split has no usable target, or a path is missing.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from collections import Counter

SPLITS = ("train", "valid", "test")


def read_list(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def read_frames(streams_csv):
    """streams.csv -> {id: frames}"""
    return {r["id"]: int(r["frames"]) for r in csv.DictReader(open(streams_csv, encoding="utf-8"))}


def videos_in(path):
    """video ids of one corpus list (field "video"; spans and singles alike)"""
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.add(json.loads(line)["video"])
    return out


def check_leakage(dyadic_videos, list_dirs, log=print):
    """-> {list file: sorted dyadic videos found in it}"""
    files = sorted(f for d in list_dirs for f in glob.glob(os.path.join(d, "*.jsonl")))
    found, t0 = {}, time.time()
    for i, f in enumerate(files, 1):
        shared = sorted(videos_in(f) & dyadic_videos)
        if shared:
            found[f] = shared
        log(f"  leakage scan {i}/{len(files)} ({time.time() - t0:.0f} s): {os.path.basename(f)}", flush=True)
    return found


def read_clip_seconds(clips_csv):
    """clips.csv -> {unit id: clip_end - clip_start} (cut clips only)"""
    out = {}
    if clips_csv and os.path.exists(clips_csv):
        for r in csv.DictReader(open(clips_csv, encoding="utf-8")):
            if r.get("clip_start") and r.get("clip_end"):
                out[f"{r['video']}__{r['lines'].replace(' ', '_')}"] = float(r["clip_end"]) - float(r["clip_start"])
    return out


def split_report(items, frames, max_seconds, clip_seconds=None, missing=None):
    """one split's list -> counts and memory numbers. missing (a set) collects the ids without a stream file.
    Memory counts are per target, so one missing unit remembered by 40 later targets counts 40 times."""
    clip_seconds = clip_seconds or {}
    missing = set() if missing is None else missing
    n = Counter(targets=len(items))
    mem_frames, ratios = [], []
    for e in items:
        parts = e.get("parts", [e["id"]])
        if not all(p in frames for p in parts):
            n["no stream file"] += 1
            missing.update(p for p in parts if p not in frames)
            continue
        dur = float(e["end"]) - float(e["start"])
        if max_seconds and dur > max_seconds:
            n[f"over {max_seconds:g} s"] += 1
        else:
            n["usable"] += 1
        secs = sum(clip_seconds.get(p, 0) for p in parts) if all(p in clip_seconds for p in parts) else dur
        if secs > 0:
            ratios.append(sum(frames[p] for p in parts) / secs)
        m = 0
        for h in e.get("history", []):
            have = [u for u in h["units"] if u in frames]
            missing.update(u for u in h["units"] if u not in frames)
            n["memory units"] += len(h["units"])
            n["memory units without stream file (counted per target)"] += len(h["units"]) - len(have)
            n["memory entries"] += 1
            n["memory entries with no unit left"] += not have
            m += sum(frames[u] for u in have)
        mem_frames.append((m, e["id"]))
    return n, mem_frames, ratios


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def yaml_paths(path):
    """the data paths in a flat 'key: value' YAML section (no yaml package needed)"""
    out = {}
    for line in open(path, encoding="utf-8"):
        k, _, v = line.split("#")[0].strip().partition(":")
        v = v.strip()
        if k in ("train", "valid", "test", "units", "features") and v:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", default="data-bin/dyadasl/lists")
    ap.add_argument("--name", default="dyadasl_v1.1")
    ap.add_argument("--streams", default="data-bin/dyadasl/shubert/streams.csv")
    ap.add_argument("--other_lists", nargs="*", default=["data-bin/ytasl/lists_clean", "data-bin/openasl/lists"],
                    help="list folders of stages 1-2 to scan for dyadic videos")
    ap.add_argument("--max_seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=30, help="expected frames per second of the clips")
    ap.add_argument("--config", default="configs/data_dyadic.yaml")
    ap.add_argument("--clips", default="data-bin/dyadasl/clips/clips.csv", help="clip times for the frame check")
    a = ap.parse_args(argv)
    bad = []

    frames = read_frames(a.streams)
    print(f"streams.csv: {len(frames)} clips with all stream files")
    lists = {s: read_list(os.path.join(a.lists, f"{a.name}_{s}.jsonl")) for s in SPLITS}

    print("\n1 Leakage")
    dyadic = {e["video"] for items in lists.values() for e in items}
    for items in lists.values():
        dyadic |= {h_u.rsplit("__", 1)[0] for e in items for h in e.get("history", []) for h_u in h["units"]}
    missing_dirs = [d for d in a.other_lists if not os.path.isdir(d)]
    for d in missing_dirs:
        print(f"  folder not found, not scanned: {d}")
        bad.append(f"leakage folder missing: {d}")
    found = check_leakage(dyadic, [d for d in a.other_lists if os.path.isdir(d)])
    for f, vids in found.items():
        print(f"  LEAK: {len(vids)} dyadic videos in {f}, e.g. {vids[:3]}")
        bad.append(f"leakage in {f}")
    if not found:
        print(f"  OK: none of the {len(dyadic)} dyadic videos is in those lists")

    print("\n2-4 Per split")
    clip_seconds = read_clip_seconds(a.clips)
    print(f"  clip times from {a.clips}: {len(clip_seconds)} clips" if clip_seconds else
          f"  {a.clips} not found: frame check uses the annotation times")
    heavy, missing = [], set()
    for s in SPLITS:
        n, mem, ratios = split_report(lists[s], frames, a.max_seconds if s != "test" else None, clip_seconds, missing)
        m = [x for x, _ in mem]
        heavy += [(x, s, i) for x, i in mem]
        print(f"  {s}: " + ", ".join(f"{k} {v}" for k, v in n.items()))
        if ratios:
            off = sum(not 0.8 * a.fps <= r <= 1.2 * a.fps for r in ratios)
            print(f"    frames per second: median {pct(ratios, .5):.1f}, 5% {pct(ratios, .05):.1f}, "
                  f"95% {pct(ratios, .95):.1f}; outside {0.8 * a.fps:g}-{1.2 * a.fps:g}: {off}")
        print(f"    memory frames per target: median {pct(m, .5)}, 95% {pct(m, .95)}, max {max(m) if m else 0}")
        if n["usable"] == 0 and s != "test":
            bad.append(f"no usable {s} target")
    print(f"  units without a stream file (distinct, targets and memory): {len(missing)}"
          + (": " + ", ".join(sorted(missing)[:20]) if missing else ""))
    print("  heaviest targets (memory frames): " + "; ".join(f"{i} ({s}) {x}" for x, s, i in sorted(heavy)[-5:][::-1]))

    print("\n5 Paths in " + a.config)
    if os.path.exists(a.config):
        for k, p in yaml_paths(a.config).items():
            ok = os.path.exists(p)
            print(f"  {k}: {p} {'OK' if ok else 'NOT FOUND'}")
            if not ok:
                bad.append(f"missing {p}")
    else:
        print("  config not found")
        bad.append(f"missing {a.config}")

    print("\n" + ("NOT READY: " + "; ".join(bad) if bad else "READY (data parts). GPU parts: train.py --check_memory"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
