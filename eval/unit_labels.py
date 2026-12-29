"""Per-target labels for the robustness checks on the main model (tracker 5.7-5.9), as a table that eval/metrics.py
(--tags FILE --where "...") and eval/subset_difference.py read like the RQ2 tags:

  confirmed        1 if the target itself is 'confirmed' (both annotators have it, same signer, time overlap >= 0.5,
                   passes all checks), else 0 (plausible / suspicious)                                   -> 5.8
  history_clean    1 if NO unit in its history (every earlier turn it may remember, as in the list) is 'suspicious';
                   0 if at least one is (TASKS doc, history-trust label)                                 -> 5.9
  history_suspicious  number of suspicious units in its history
  words            words of the reference (whitespace split, as NLL/word)
  seconds          length of the clip in whole seconds
  len_group        0, 1, 2, ... by --by words|seconds and --cuts (upper bounds of each group but the last; -1 without
                   --by), set
                   before looking at any result                                                          -> 5.7
                   e.g. --by words --cuts 13 40  ->  0: <= 13 words, 1: 14-40, 2: 41+

Trust levels come from the dataset table (dataset/dyadasl_v1.1.csv, column confidence), joined on the unit id.

    python eval/unit_labels.py --split test --by words --cuts 13 40
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data.build_lists import unit_id  # noqa: E402

FIELDS = ["id", "video", "confirmed", "history_clean", "history_suspicious", "words", "seconds", "len_group"]


def trust_levels(dataset):
    return {unit_id(r["video"], r["lines"]): r["confidence"] for r in csv.DictReader(open(dataset, encoding="utf-8"))}


def group_of(x, cuts):
    for i, c in enumerate(cuts):
        if x <= c:
            return i
    return len(cuts)


def labels(items, trust, by=None, cuts=()):
    out = []
    for r in items:
        hist = [u for h in r.get("history", []) for u in h["units"]]
        sus = sum(1 for u in hist if trust.get(u) == "suspicious")
        conf = r.get("confidence") or trust.get(r["id"], "")
        words, secs = len(r["text"].split()), float(r["end"]) - float(r["start"])
        out.append(dict(id=r["id"], video=r["video"], confirmed=int(conf == "confirmed"), history_clean=int(sus == 0),
                        history_suspicious=sus, words=words, seconds=int(round(secs)),
                        len_group=group_of(words if by == "words" else secs, cuts) if by else -1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_config", default="configs/data_dyadic.yaml")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv")
    ap.add_argument("--by", choices=["words", "seconds"], default=None, help="length groups by words or seconds")
    ap.add_argument("--cuts", type=float, nargs="*", default=[], help="upper bound of each group but the last")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.by and not a.cuts:
        raise SystemExit("--by needs --cuts")
    if list(a.cuts) != sorted(a.cuts):
        raise SystemExit("--cuts must go up")
    from model.config import load_config
    d = load_config(a.data_config)["data"]
    items = [json.loads(l) for l in open(d[a.split], encoding="utf-8") if l.strip()]
    rows = labels(items, trust_levels(a.dataset), a.by, a.cuts)
    out = a.out or os.path.join(os.path.dirname(d[a.split]), f"labels_{a.split}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"{a.split}: {n} targets")
    print(f"  confirmed {sum(r['confirmed'] for r in rows)}, other {n - sum(r['confirmed'] for r in rows)}")
    print(f"  history clean {sum(r['history_clean'] for r in rows)}, with a suspicious earlier unit "
          f"{n - sum(r['history_clean'] for r in rows)}")
    if a.by:
        c = Counter(r["len_group"] for r in rows)
        edges = [0] + list(a.cuts)
        for g in range(len(a.cuts) + 1):
            lo = edges[g] if g == 0 else edges[g]
            span = f"<= {a.cuts[0]:g}" if g == 0 else (f"> {a.cuts[-1]:g}" if g == len(a.cuts) else
                                                     f"{lo:g} < x <= {a.cuts[g]:g}")
            print(f"  len_group {g} ({a.by} {span}): {c.get(g, 0)}")
    print(f"-> {out}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
