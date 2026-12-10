"""Build DyadASL v1.1: v1 plus the tool's second opinion for the annotator-2-only train videos.
Automatic rules, no review (agreed with the user, 2026-12-10).

  * Videos in decisions/v1_1_drop_videos.csv are left out completely (with the reason in that file).
  * Every other video not in decisions/v1_1_videos.txt: the v1 rows, unchanged.
  * The listed videos: units from the new merge (tool files added), then
      1. all earlier review answers and text edits, exactly as for v1 (apply_review.apply);
      2. for units without an answer:
           disputed   -> annotator 2's version (the merge already keeps it), target
                         (v1 review chose annotator 2 in 55 of 69 disputed cards)
           tool-only  -> kept as a target (v1 review: real signing in 49 of 59 tool-only cards)
           suspicious -> memory only, not a target (as in v1 for unreviewed suspicious units)
      3. names: a tool name that annotator 2 spelled differently in the same video gets annotator 2's
         name when one contains the other ("Dr. IV Mirus" -> "Mirus"); "... interpreter (for X)" gets
         annotator 2's name for X with role interpreter_for (as in v1).

Usage:
  python data/build_v1_1.py --turns merged_v1_1/turns_merged.csv --out dataset/dyadasl_v1.1.csv
Writes the dataset, a .report.txt, and a .meta.json. Never overwrites an existing file.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import apply_review as ar  # noqa: E402

V1 = os.path.join(ROOT, "dataset", "dyadasl_v1.csv")
VIDEOS = os.path.join(ROOT, "decisions", "v1_1_videos.txt")
DROP = os.path.join(ROOT, "decisions", "v1_1_drop_videos.csv")
INTERP = re.compile(r"interpreter\s*\(for (.+?)\)", re.I)


def read_videos(path=VIDEOS):
    return [l.split("#")[0].strip() for l in open(path, encoding="utf-8") if l.split("#")[0].strip()]


def fix_name(name, a2_names):
    """-> (name, role or None, how) for a name annotator 2 did not use in this video."""
    if name in a2_names or not name:
        return name, None, ""
    m = INTERP.search(name)
    if m:
        hits = [n for n in a2_names if m.group(1).lower() in n.lower() or n.lower() in m.group(1).lower()]
        if len(hits) == 1:
            return hits[0], "interpreter_for", f"{name!r} -> {hits[0]!r} (interpreter_for)"
    hits = [n for n in a2_names if n.lower() in name.lower() or name.lower() in n.lower()]
    if len(hits) == 1:
        return hits[0], None, f"{name!r} -> {hits[0]!r}"
    return name, None, f"{name!r} left as is (no single match in {sorted(a2_names)})"


def auto_rules(units):
    """Rules 2 and 3 on the units of the listed videos (after apply_review.apply). Returns a log."""
    log = []
    a2 = defaultdict(set)
    for u in units:
        if u["source"] == "annotator2" and u["signer"]:
            a2[u["video"]].add(u["signer"])
    for u in units:
        new, role, how = fix_name(u["signer"], a2[u["video"]])
        if how:
            log.append(f"{u['video']} {u['lines']}: name {how}")
            u["signer"] = new
            if role:
                u["signer_role"] = role
        if u["review"]:
            continue
        if u.get("plausible_kind") == "tool_only" and u["target_reason"].startswith("tool-only"):
            u["target"], u["target_reason"], u["review"] = "yes", "", "auto:tool_only_kept"
        elif u.get("plausible_kind") == "disputed":
            u["review"] = "auto:annotator2"
        elif u["confidence"] == "suspicious":
            u["review"] = "auto:memory_only"
    return log


def read_drop(path=DROP):
    return {r["video"]: r["reason"] for r in csv.DictReader(open(path, encoding="utf-8"))} if os.path.exists(path) else {}


def build(v1_rows, new_rows, videos, answers, edits, split, drop=()):
    vs = set(videos)
    keep = [r for r in v1_rows if r["video"] not in vs and r["video"] not in drop]
    new_rows = [r for r in new_rows if r["video"] not in drop]
    fresh, log, unmatched = ar.apply([r for r in new_rows if r["video"] in vs], answers, edits, split)
    log += auto_rules(fresh)
    order = {v: i for i, v in enumerate(dict.fromkeys(r["video"] for r in v1_rows))}
    out = sorted(keep + fresh, key=lambda r: (order.get(r["video"], len(order)), float(r["start"] or 0)))
    unmatched = [k for k in unmatched if k[1] in vs]
    return out, log, unmatched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turns", required=True, help="merge with the new tool files (e.g. merged_v1_1/turns_merged.csv)")
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset", "dyadasl_v1.1.csv"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; write a new version name instead")
    v1 = list(csv.DictReader(open(V1, encoding="utf-8")))
    new = list(csv.DictReader(open(a.turns, encoding="utf-8")))
    videos = read_videos()
    has_tool = {r["video"] for r in new if r.get("tool_start")}
    missing = [v for v in videos if v not in has_tool]
    if missing:
        sys.exit(f"no tool lines in the new merge for {missing}: remove them from {VIDEOS} or add their tool files")
    split = {}
    for p in ar.SPLITS:
        if os.path.exists(p):
            split.update({r["video"]: r["split"] for r in csv.DictReader(open(p, encoding="utf-8"))})
    edits = ({(r["video"], r["lines"]): r for r in csv.DictReader(open(ar.TEXT_EDITS, encoding="utf-8"))}
             if os.path.exists(ar.TEXT_EDITS) else {})
    drop = read_drop()
    out, log, unmatched = build(v1, new, videos, ar.read_answers(), edits, split, drop)
    log = [f"{v}: whole video left out ({why})" for v, why in drop.items()] + log
    fields = list(v1[0].keys())
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    vs = set(videos)
    t = Counter((u["split"], u["target"]) for u in out)
    old = Counter((u["split"], u["target"]) for u in v1)
    changed = [u for u in out if u["video"] in vs]
    lines = [f"DyadASL v1.1: {len(out)} units ({len(out) - len(v1):+d} vs v1), {len({u['video'] for u in out})} videos; "
             f"{len(videos)} videos rebuilt with the tool's second opinion ({len(changed)} units there, "
             f"{sum(1 for u in v1 if u['video'] in vs)} in v1)",
             "Targets per split: " + ", ".join(f"{s} {t[(s, 'yes')]} (v1 {old[(s, 'yes')]})"
                                              for s in ("train", "valid", "test")),
             "Automatic rules in the rebuilt videos: " + ", ".join(
                 f"{k} {v}" for k, v in Counter(u["review"] for u in changed if u["review"].startswith("auto:")).items()),
             "Not a target in the rebuilt videos: " + ", ".join(
                 f"{k} {v}" for k, v in Counter(u["target_reason"] for u in changed if u["target"] == "no").most_common()),
             "Videos left out: " + (", ".join(f"{v} ({sum(1 for u in v1 if u['video'] == v)} units in v1)"
                                               for v in drop) or "none"),
             f"Earlier answers that matched no unit in the rebuilt videos ({len(unmatched)}): "
             + ", ".join(f"{s}|{v}|{l}" for s, v, l in unmatched), "", "Log:"] + log
    base = os.path.splitext(a.out)[0]
    open(base + ".report.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    meta = dict(name="DyadASL v1.1", made="2026-12-10", sha256=hashlib.sha256(open(a.out, "rb").read()).hexdigest(),
                units=len(out), videos=len({u["video"] for u in out}),
                targets={s: t[(s, "yes")] for s in ("train", "valid", "test")},
                rebuilt_videos=videos, dropped_videos=drop, made_by="data/build_v1_1.py from dataset/dyadasl_v1.csv + " + a.turns)
    json.dump(meta, open(base + ".meta.json", "w", encoding="utf-8"), indent=1)
    print("\n".join(lines[:6]))
    print(f"Wrote {a.out} (+ .report.txt, .meta.json)")


if __name__ == "__main__":
    main()
