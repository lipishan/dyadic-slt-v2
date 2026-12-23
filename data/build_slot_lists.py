"""Lists for the slot pretraining (ICAE-style step 2, user 2026-12-23): OpenASL + dyadic clips with their English, no
memory. Each clip also gets next_text: the English of the next unit of the same video (by start time; OpenASL: the
signer's next sentence, dyadic: the next unit, often the partner's), the target of the "continue" task (user 17:59);
the last unit of a video has none. Train = OpenASL train + dyadic train; valid = OpenASL valid + dyadic valid (selection only). No test list.
The two stream indexes are merged into one streams.csv with absolute paths.

    python data/build_slot_lists.py
    -> data-bin/slots/train.jsonl, valid.jsonl, streams.csv

Checks (stops with an error): an id in both corpora; a dyadic valid / test video (in either corpus) or an OpenASL
valid / test clip in the train list.
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from model.config import load_config  # noqa: E402
from model.data import read_index  # noqa: E402

KEEP = ("id", "video", "text", "start", "end", "parts", "next_text")


def read_list(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def strip(r):
    """a target without its memory (history)"""
    return {k: r[k] for k in KEEP if k in r}


def next_texts(units_csv):
    """units.csv -> {unit id: English of the next unit of the same video (by start time)}"""
    by = {}
    for r in csv.DictReader(open(units_csv, encoding="utf-8")):
        by.setdefault(r["video"], []).append((float(r["start"]), float(r["end"]), r["id"], r["text"]))
    out = {}
    for us in by.values():
        us.sort()
        for a, b in zip(us, us[1:]):
            out[a[2]] = b[3]
    return out


def build(openasl, dyadic, out):
    o, d = load_config(openasl)["data"], load_config(dyadic)["data"]
    idx_o, idx_d = read_index(o["features"]), read_index(d["features"])
    both = set(idx_o) & set(idx_d)
    if both:
        raise SystemExit(f"{len(both)} ids are in both stream indexes, e.g. {sorted(both)[:3]}")
    lists = {s: {"openasl": read_list(o[s]), "dyadic": read_list(d[s])} for s in ("train", "valid")}
    nxt = {"openasl": next_texts(o["units"]), "dyadic": next_texts(d["units"])}
    for s in lists:
        for c, rows in lists[s].items():
            for r in rows:
                if nxt[c].get(r["id"]):
                    r["next_text"] = nxt[c][r["id"]]
    held_out_videos = {r["video"] for s in ("valid", "test") for r in read_list(d[s])}
    held_out_ids = {r["id"] for s in ("valid", "test") for r in read_list(o[s])}
    train = [strip(r) for c in ("openasl", "dyadic") for r in lists["train"][c]]
    bad = [r["id"] for r in lists["train"]["dyadic"] if r["video"] in held_out_videos]
    bad += [r["id"] for r in lists["train"]["openasl"] if r["id"] in held_out_ids or r["video"] in held_out_videos]
    if bad:
        raise SystemExit(f"leakage: {len(bad)} train clips are from held-out data, e.g. {bad[:3]}")
    valid = [strip(r) for c in ("openasl", "dyadic") for r in lists["valid"][c]]
    os.makedirs(out, exist_ok=True)
    for name, rows in (("train", train), ("valid", valid)):
        with open(os.path.join(out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    rows = list(idx_o.values()) + list(idx_d.values())
    cols = ["id", "frames"] + sorted({k for r in rows for k in r} - {"id", "frames"})
    with open(os.path.join(out, "streams.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    counts = {s: {c: len(v) for c, v in lists[s].items()} for s in lists}
    print(f"train: {len(train)} clips (OpenASL {counts['train']['openasl']}, dyadic {counts['train']['dyadic']}); "
          f"valid: {len(valid)} (OpenASL {counts['valid']['openasl']}, dyadic {counts['valid']['dyadic']}); "
          f"streams index: {len(rows)} clips -> {out}", flush=True)
    for name, rows in (("train", train), ("valid", valid)):
        print(f"{name}: {sum(1 for r in rows if r.get('next_text'))} of {len(rows)} clips have a next unit "
              f"(continue task)", flush=True)
    print(f"leakage check: no dyadic valid/test video ({len(held_out_videos)} videos) and no OpenASL valid/test clip "
          f"in train", flush=True)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openasl", default=os.path.join(ROOT, "configs", "data_openasl.yaml"))
    ap.add_argument("--dyadic", default=os.path.join(ROOT, "configs", "data_dyadic.yaml"))
    ap.add_argument("--out", default="data-bin/slots")
    a = ap.parse_args(argv)
    build(a.openasl, a.dyadic, a.out)


if __name__ == "__main__":
    main()
