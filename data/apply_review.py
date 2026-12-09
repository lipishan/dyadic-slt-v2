"""Apply every review answer and decision to the merged table and save the frozen dataset (C5).

Reads
  --turns       merged table (merge_annotations.py output, e.g. merged_v3/turns_merged.csv)
  decisions/review_answers/*.csv   the user's answers (a later file wins for the same card)
  decisions/text_edits.csv         text changes from the user's notes
  splits/dyadic_split_v1.csv (+ _additions.csv)
Writes
  --out  (default dataset/dyadasl_v1.csv): every unit, with split, the review answer applied,
         `target` (yes/no: used as a translation target) and `target_reason`
  --out with .report.txt: what each answer changed, and answers that matched no unit

What the answers do (agreed with the user, 2026-12-02 .. 12-09)
  C suspicious   ok -> usable; times given -> the user's times; unsure -> memory only
  F tool-only    signs -> usable (user's times if given); nobody -> removed; unsure -> memory only
  D disputed     annotator2 -> his version; tool -> the tool's times and signer;
                 both_wrong + times -> the user's times; both_wrong, no times -> removed;
                 unsure -> memory only
  A, N names and G, E checks are already applied by the merge (signer_map, name_pairs, decisions).
Translation target = yes unless: memory-only video, signer role several / context_clip, still
suspicious or tool-only (not confirmed in review), or the review said unsure.
The output file is never overwritten (frozen, like the split): use a new version name instead.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANSWERS = os.path.join(ROOT, "decisions", "review_answers")
TEXT_EDITS = os.path.join(ROOT, "decisions", "text_edits.csv")
SPLITS = [os.path.join(ROOT, "splits", f) for f in ("dyadic_split_v1.csv", "dyadic_split_v1_additions.csv")]
SAME_NUMBERING = {"OaSmZgZIbeI"}       # both annotators number lines by transcript line: "tool 9" = "9"
NO_TARGET_ROLES = {"several", "context_clip", "drop"}


def read_answers(folder=ANSWERS):
    """{(section, video, lines): answer row}; files are read in name order, so a later file wins."""
    out = {}
    for fn in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not fn.endswith(".csv"):
            continue
        for r in csv.DictReader(open(os.path.join(folder, fn), encoding="utf-8")):
            if r.get("section") and (r.get("answer") or r.get("start") or r.get("end")):
                out[(r["section"], r["video"], r["lines"])] = dict(r, file=fn)
    return out


def keys_for(u):
    """The answer keys a unit can have (its lines, and for SAME_NUMBERING videos 'tool N' = 'N')."""
    ls = {u["lines"]}
    if u["video"] in SAME_NUMBERING and u["lines"].startswith("tool "):
        ls.add(u["lines"][5:])
    return ls


def apply_text_edit(text, action, piece):
    if action == "keep_until":
        i = text.find(piece)
        return text[:i + len(piece)] if i >= 0 else text
    if action == "remove":
        return " ".join(text.replace(piece, " ").split())
    raise ValueError(f"unknown text edit {action!r}")


def drop_same_numbering_copies(units):
    """In SAME_NUMBERING videos annotator 2's line N and the tool's "tool N" are the same transcript line;
    when both exist (not paired because their times differ), keep annotator 2's and drop the copy."""
    have = {(u["video"], u["lines"]) for u in units}
    keep = [u for u in units if not (u["video"] in SAME_NUMBERING and u["lines"].startswith("tool ")
                                     and (u["video"], u["lines"][5:]) in have)]
    return keep, len(units) - len(keep)


def apply(units, answers, edits, split):
    used, log, out = set(), [], []
    units, n_copies = drop_same_numbering_copies(units)
    if n_copies:
        log.append(f"removed {n_copies} tool copies of annotator-2 lines in {sorted(SAME_NUMBERING)}")
    for u in units:
        u = dict(u, split=split.get(u["video"], ""), review="", target="", target_reason="")
        hit = next(((s, u["video"], l) for s in "CFD" for l in keys_for(u) if (s, u["video"], l) in answers), None)
        a = answers.get(hit) if hit else None
        used |= {(s, u["video"], l) for s in "CFD" for l in keys_for(u) if (s, u["video"], l) in answers}
        drop, unsure = False, False
        if a:
            sec, ans = hit[0], a["answer"]
            st, en = a.get("start"), a.get("end")
            if sec == "D" and ans == "tool" and u.get("tool_start"):
                u["start"], u["end"] = u["tool_start"], u["tool_end"]
                u["signer"] = u.get("tool_signer") or u["signer"]
            if sec == "D" and ans == "both_wrong" and not (st or en):
                drop = True
            if sec == "F" and ans == "nobody":
                drop = True
            if ans == "unsure":
                unsure = True
            if not drop and (st or en):
                u["start"], u["end"] = st or u["start"], en or u["end"]
            u["review"] = f"{sec}:{ans or 'times'}"
            log.append(f"{u['video']} {u['lines']}: {sec} {ans or 'times'}"
                       + (f" -> {u['start']}-{u['end']}" if (st or en) and not drop else "")
                       + (" -> removed" if drop else "") + (" -> memory only" if unsure else ""))
        if drop:
            continue
        e = edits.get((u["video"], u["lines"]))
        if e:
            new = apply_text_edit(u["text"], e["action"], e["text"])
            if new != u["text"]:
                log.append(f"{u['video']} {u['lines']}: text edited ({e['action']})")
                u["text"], u["words"] = new, str(len(new.split()))
        if u.get("start") and u.get("end"):
            u["duration"] = f"{float(u['end']) - float(u['start']):.3f}"
        reviewed_ok = a is not None and not unsure
        reason = ("memory-only video" if u.get("memory_only") == "yes" else
                  f"signer role {u['signer_role']}" if u.get("signer_role") in NO_TARGET_ROLES else
                  "review: unsure" if unsure else
                  "suspicious, not confirmed in review" if u["confidence"] == "suspicious" and not reviewed_ok else
                  "tool-only line, not confirmed in review" if u.get("plausible_kind") == "tool_only"
                  and not reviewed_ok else "")
        u["target"], u["target_reason"] = ("no", reason) if reason else ("yes", "")
        out.append(u)
    unmatched = sorted(k for k in answers if k[0] in "CFD" and k not in used)
    return out, log, unmatched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turns", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset", "dyadasl_v1.csv"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists and is frozen; write a new version (e.g. dyadasl_v1.1.csv) instead")
    units = list(csv.DictReader(open(a.turns, encoding="utf-8")))
    split = {}
    for p in SPLITS:
        if os.path.exists(p):
            split.update({r["video"]: r["split"] for r in csv.DictReader(open(p, encoding="utf-8"))})
    edits = ({(r["video"], r["lines"]): r for r in csv.DictReader(open(TEXT_EDITS, encoding="utf-8"))}
             if os.path.exists(TEXT_EDITS) else {})
    out, log, unmatched = apply(units, read_answers(), edits, split)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fields = list(units[0].keys()) + ["split", "review", "target", "target_reason"]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    from collections import Counter
    t = Counter((u["split"], u["target"]) for u in out)
    lines = [f"Units: {len(out)} (removed by review: {len(units) - len(out)})",
             "Targets per split: " + ", ".join(f"{s or 'none'} {t[(s, 'yes')]} of {t[(s, 'yes')] + t[(s, 'no')]}"
                                              for s in ("train", "valid", "test", "")),
             "Not a target because: " + ", ".join(f"{k} {v}" for k, v in Counter(
                 u["target_reason"] for u in out if u["target"] == "no").most_common()),
             f"Answers that matched no unit ({len(unmatched)}; check these): "
             + ", ".join(f"{s}|{v}|{l}" for s, v, l in unmatched), "", "What each answer did:"] + log
    rep = os.path.splitext(a.out)[0] + ".report.txt"
    open(rep, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))
    print(f"Wrote {a.out} and {rep}")


if __name__ == "__main__":
    main()
