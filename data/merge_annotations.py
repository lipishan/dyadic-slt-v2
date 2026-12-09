#!/usr/bin/env python3
"""Merge annotator 2 and annotator 1 (the tool) into ONE turn table for all videos.

Rules (agreed 2026-11-25):
  Videos both annotated:
    - use annotator 2's turn by default;
    - annotator 2 skipped a signed line but the tool has it        -> use the tool's turn;
    - annotator 2's turn fails a check but the tool's passes       -> use the tool's turn.
  Lines are paired by their words in order, not by line number (2026-12-02, see
  compare_annotators.pair_lines): the tool may cut one annotator-2 line into several pieces.
  A tool line with no annotator-2 partner in a shared video gets plausible_kind = tool_only:
  annotator 2 was told to leave out non-signing, so it goes to review before it is used.
  Videos only one source annotated: use that source.
  Every turn gets the same automatic checks, a `source` and a `confidence`:
    confirmed  - chosen turn passes all checks AND both sources agree
                 (time overlap >= 0.5 and same signer)
    plausible  - passes all checks, but only one source has it (plausible_kind = single_source)
                 or both have it and disagree (plausible_kind = disputed)
    suspicious - fails a check -> we spot-check it; otherwise history text only
  (A pose check of hand movement can later raise single-source turns to confirmed.)

  python data/merge_annotations.py --ann2_dir ANN2_DIR --tool_dir TOOL_DIR \
      --out_dir merged/
(Annotation-first since 2026-12-02: units, times, signers and English come only from the
annotations. Transcripts are not read; --transcript_dir is accepted and ignored.)

Outputs in out_dir:
  turns_merged.csv  one row per turn: chosen times, signer, source, confidence, reasons,
                    and both sources' times for comparison
  inventory.csv     one row per video: which files exist, kind (both / ann2_only / tool_only),
                    counts per confidence
  report.txt        plain-language summary (also printed)
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_annotations import (ANN_PATTERN, TOOL_PATTERN, WPS_MAX, WPS_MIN,  # noqa: E402
                               check_turns, order_and_overlap, read_ann2, same_person)
from compare_annotators import A1_COLS, combine, iou, load_a1, pair_lines  # noqa: E402

# A turn "fails a check" if it has one of these flags. Name mismatches are NOT here on purpose:
# names are not yet unified across spellings (that is the signer-name table, a later step).
HARD_FLAGS = {"speed_implausible", "end_before_start", "no_signer",
              "line_order_differs_from_time_order", "overlaps_same_signer"}
AGREE_IOU = 0.5
# Same video saved under a longer name by the tool (e.g. "3viYpepHz9k_no_sub"): map to the real id,
# otherwise one video is counted twice and could end up in both train and test.
ID_SUFFIXES = ("_no_sub",)


def base_id(vid):
    for suf in ID_SUFFIXES:
        if vid.endswith(suf):
            return vid[:-len(suf)]
    return vid

FIELDS = ["video", "line", "lines", "tool_lines", "memory_only", "turn_id", "start", "end", "duration", "signer", "signer_role",
          "source", "confidence",
          "plausible_kind", "reasons",
          "words", "wps", "overlaps_partner", "likely_backchannel", "text",
          "a2_start", "a2_end", "a2_signer", "tool_start", "tool_end", "tool_signer", "iou"]


def hard(row):
    return sorted(set(row["flags"]) & HARD_FLAGS)


def read_tool(tool_path):
    return [dict(line=i, start=t["start"], end=t["end"], signer=t["signer"] or "", text=t["text"],
                 sign_id=None) for i, t in sorted(load_a1(tool_path).items())]


def tool_kinds(tool_path):
    """Counts of the tool's annotation_type values (catches files where nothing is 'signed')."""
    with open(tool_path, newline="", encoding="utf-8-sig") as f:
        return Counter((r.get(A1_COLS["kind"]) or "").strip() for r in csv.DictReader(f))


def fill_signer_from_tool(A, T):
    """Annotator 2 left the signer blank and the text has no name: use the tool's signer, if any."""
    for line, a in A.items():
        t = T.get(line)
        if "no_signer" in a["flags"] and t and t["signer"]:
            a["signer"], a["signer_source"] = t["signer"], "tool"
            a["flags"] = [f for f in a["flags"] if f != "no_signer"] + ["signer_filled_from_tool"]


def map_labels(vid, raw, label_map):
    """Replace a label by the person the user named for it in this video (decisions/signer_map.csv)."""
    for r in raw:
        hit = label_map.get((vid, (r["signer"] or "").strip()))
        if hit:
            r["signer"] = hit[0]
    return raw


def merge_video(vid, ann2_path, tool_path, label_map=None, pair_map=None, inside_rule=True):
    """Annotation-first (2026-12-02): only annotator 2 and the tool are read; no transcript."""
    label_map = label_map or {}
    raw_a = map_labels(vid, read_ann2(ann2_path), label_map) if ann2_path else []
    raw_t = map_labels(vid, read_tool(tool_path), label_map) if tool_path else []
    A = {r["line"]: r for r in check_turns(vid, raw_a, None)} if raw_a else {}
    tool_lines, extra = {}, []
    if raw_a and raw_t:                         # shared video: pair by words, not by line number
        tool_by_line = {r["line"]: r for r in raw_t}
        pairs = pair_lines({r["line"]: r for r in raw_a}, tool_by_line)
        partners = [dict(combine([tool_by_line[j] for j in js]), line=i, sign_id=None)
                    for i, js in pairs.items()]
        T = {r["line"]: r for r in check_turns(vid, partners, None)} if partners else {}
        tool_lines = {i: js for i, js in pairs.items()}
        used = {j for js in pairs.values() for j in js}
        extra = check_turns(vid, [r for r in raw_t if r["line"] not in used], None)
    else:
        T = {r["line"]: r for r in check_turns(vid, raw_t, None)} if raw_t else {}
        tool_lines = {i: [i] for i in T}
    fill_signer_from_tool(A, T)
    # review N: on lines where the tool says X and annotator 2 says Y, the user named who really signs
    for line in set(A) & set(T):
        hit = (pair_map or {}).get((vid, T[line]["signer"], A[line]["signer"]))
        if hit:
            A[line]["signer"] = T[line]["signer"] = hit[0]
    kind = "both" if A and T or A and extra else ("ann2_only" if A else "tool_only")
    # How much of the tool's signing time annotator 2 covers. Below PARTIAL_COVERAGE he skipped big
    # parts, so a line only the tool has is not "left out on purpose": no review card (user, 2026-12-03).
    span = lambda rows: sum(max(0.0, r["end"] - r["start"]) for r in rows
                            if r.get("start") is not None and r.get("end") is not None)
    cov = round(span(raw_a) / span(raw_t), 3) if raw_a and raw_t and span(raw_t) else ""
    partial = kind == "both" and cov != "" and cov < PARTIAL_COVERAGE

    # A tool-only line that lies inside one of annotator 2's lines (same signer) is signing his time
    # covers but his text misses: his long lines hold only part of the turn. For that stretch the tool's
    # lines replace his line; the turn (signer, start, end) stays the same (user, 2026-12-08).
    replaced = {}
    if kind == "both" and extra and inside_rule:
        def inside(a, t):
            ov = max(0.0, min(a["end"], t["end"]) - max(a["start"], t["start"]))
            return ov >= INSIDE_SHARE * max(t["end"] - t["start"], 1e-6)
        keep = []
        for t in extra:
            # only lines the tool also has (paired by words), so none of his words are thrown away
            host = next((i for i, a in sorted(A.items()) if tool_lines.get(i)
                         and same_person(a["signer"], t["signer"]) and inside(a, t)), None)
            (replaced.setdefault(host, []) if host is not None else keep).append(t)
        extra = keep

    out = []
    for t in extra:                             # only the tool has it, in a video annotator 2 did
        out.append(dict(t, source="tool", agree=False, a2=None, tool=t, iou="", numbering="tool",
                        tool_line_list=[t["line"]],
                        reasons=[f"annotator2 skipped this line; he covers only {cov:.0%} of the tool's "
                                 f"signing time in this video, so it is kept as single source"] if partial else
                                ["annotator2 skipped this line (only the tool has it: check whether "
                                 "someone signs here)"]))
    for i, inner in sorted(replaced.items()):
        raw = [tool_by_line[j] for j in sorted(set(tool_lines.get(i, [])) | {t["line"] for t in inner})]
        for r in raw:
            hit = (pair_map or {}).get((vid, r["signer"], A[i]["signer"]))
            if hit:
                r["signer"] = hit[0]
        for t in check_turns(vid, raw, None):
            out.append(dict(t, source="tool", agree=False, a2=None, tool=t, iou="", numbering="tool",
                            tool_line_list=[t["line"]], inside_a2=i,
                            reasons=[f"annotator 2's line {i} covers this stretch but his text misses part of "
                                     f"it, so the tool's lines are used for it (same turn)"]))
    for line in sorted(set(A) | set(T)):
        if line in replaced:
            continue
        a, t = A.get(line), T.get(line)
        agree = bool(a and t and iou(a, t) >= AGREE_IOU and
                     (not a["signer"] or not t["signer"] or same_person(a["signer"], t["signer"])))
        reasons = []
        if a and t:
            if not hard(a):
                chosen, source = a, "annotator2"
            elif not hard(t):
                chosen, source = t, "tool"
                reasons.append("annotator2 failed: " + ",".join(hard(a)))
            else:
                chosen, source = a, "annotator2"
            if not agree:
                reasons.append("sources disagree")
        elif a:
            chosen, source = a, "annotator2"
        else:
            chosen, source = t, "tool"
            if A:
                reasons.append("annotator2 skipped this line")
        if "signer_filled_from_tool" in chosen["flags"]:
            reasons.append("signer filled from tool")
        out.append(dict(chosen, source=source, agree=agree, reasons=reasons,
                        a2=a, tool=t, iou=round(iou(a, t), 3) if a and t else "",
                        numbering="ann2" if a else "tool", tool_line_list=tool_lines.get(line, [])))

    for x in out:
        x["line_list"] = [x["line"]]
    out = join_pieces(out)
    order_and_overlap(out)                      # mixing sources can create new order problems
    add_turn_ids(out)
    for x in out:
        x["in_shared"] = kind == "both"
        h = hard(x)
        if h:
            x["confidence"] = "suspicious"
            x["reasons"].append("fails: " + ",".join(h))
        else:
            x["confidence"] = "confirmed" if x["agree"] else "plausible"
        # plausible has two kinds: only one source has it, or both have it and disagree
        x["plausible_kind"] = ("" if x["confidence"] != "plausible" else
                               "disputed" if x["a2"] and x["tool"] else
                               "tool_only" if kind == "both" and not x["a2"] and not partial
                               and not x.get("inside_a2")
                               else "single_source")
        x["ann2_coverage"] = cov
    return out, kind


SENTENCE_END = re.compile(r"[.?!…][\"'”’)\]]*\s*$")
JOIN_GAP_S = 2.0


def join_pieces(units):
    """Join caption pieces into sentences: the next transcript line by the same signer and the
    same source, starting within JOIN_GAP_S, is glued on while the text so far has no sentence end.
    'called The Cane Lane.' stays alone; 'I had a hook that I had' + 'to use to get across.' join."""
    units = sorted(units, key=lambda x: x["start"])
    out = []
    for x in units:
        p = out[-1] if out else None
        if (p and x["signer"] == p["signer"] and x["source"] == p["source"]
                and x.get("numbering") == p.get("numbering")
                and x["line"] == p["line_list"][-1] + 1
                and x["start"] - p["end"] <= JOIN_GAP_S
                and not SENTENCE_END.search(p["text_clean"])):
            p["end"] = max(p["end"], x["end"])
            p["duration"] = round(p["end"] - p["start"], 3)
            p["text_clean"] = (p["text_clean"] + " " + x["text_clean"]).strip()
            p["words"] += x["words"]
            p["wps"] = round(p["words"] / p["duration"], 2) if p["duration"] > 0 else float("inf")
            p["line_list"].append(x["line"])
            p["tool_line_list"] = p.get("tool_line_list", []) + x.get("tool_line_list", [])
            p["agree"] = p["agree"] and x["agree"]
            p["reasons"] += [r for r in x["reasons"] if r not in p["reasons"]]
            p["flags"] = sorted((set(p["flags"]) | set(x["flags"])) - {"speed_implausible"})
            if not (WPS_MIN <= p["wps"] <= WPS_MAX):           # speed judged on the whole sentence
                p["flags"].append("speed_implausible")
            p["iou"] = ""                                      # per-piece overlap no longer applies
        else:
            out.append(x)
    return sorted(out, key=lambda x: x["line"])


def add_turn_ids(units):
    """turn_id: number of the speaking turn (a run of one signer). A back-channel does not end
    the other person's turn; it gets the number of the turn it interrupts."""
    tid, current = 0, None
    for x in sorted(units, key=lambda x: x["start"]):
        if not x["likely_backchannel"] and x["signer"] != current:
            tid, current = tid + 1, x["signer"]
        x["turn_id"] = max(tid, 1)


def to_row(x):
    a, t = x["a2"] or {}, x["tool"] or {}
    ll = x["line_list"]
    lines = f"{ll[0]}-{ll[-1]}" if len(ll) > 1 else str(ll[0])
    if x.get("numbering") == "tool" and x["a2"] is None and x["source"] == "tool" and x.get("in_shared"):
        lines = "tool " + lines                  # the tool's own numbers, not annotator 2's
    tl = x.get("tool_line_list") or []
    return dict(video=x["video"], line=x["line"], lines=lines,
                tool_lines=(f"{tl[0]}-{tl[-1]}" if len(tl) > 1 and tl == list(range(tl[0], tl[-1] + 1))
                            else " ".join(map(str, tl))),
                turn_id=x["turn_id"], start=x["start"], end=x["end"],
                duration=x["duration"], signer=x["signer"], source=x["source"],
                confidence=x["confidence"], plausible_kind=x["plausible_kind"],
                reasons="; ".join(x["reasons"]), words=x["words"],
                wps=x["wps"], overlaps_partner=x["overlaps_partner"],
                likely_backchannel=x["likely_backchannel"], text=x["text_clean"],
                a2_start=a.get("start", ""), a2_end=a.get("end", ""), a2_signer=a.get("signer", ""),
                tool_start=t.get("start", ""), tool_end=t.get("end", ""),
                tool_signer=t.get("signer", ""), iou=x["iou"])


def video_ids(folder, pattern):
    """{video id: file}. A newer 'VID..._updated.csv' file wins over 'VID....csv'."""
    if not folder:
        return {}
    out = {}
    for updated in (False, True):               # plain files first, updated ones overwrite them
        pat = pattern.replace(".csv", "_updated.csv") if updated else pattern
        suffix = pat.format(vid="")
        for p in sorted(glob.glob(os.path.join(folder, pat.format(vid="*")))):
            name = os.path.basename(p)[:-len(suffix)]
            if not updated and name.endswith("_updated"):
                continue
            vid = base_id(name)
            if vid in out and not updated:
                print(f"warning: two files for video {vid} in {folder}; using {os.path.basename(out[vid])}")
                continue
            out[vid] = p
    return out


DECISIONS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "decisions", "video_decisions.csv")
KNOWN_DECISIONS = {"use_tool_only", "use_both", "memory_only", "no_inside_rule"}   # memory_only: normal merge, no targets   # use_both = normal merge (kept as a record of a reverted decision)
INSIDE_SHARE = 0.5          # a tool-only line at least half inside an annotator-2 line (same signer)
SHORT_DISPUTED_WORDS = 5    # disputed units this short: annotator 2's version (36 of 43 checked were his)
PARTIAL_COVERAGE = 0.5      # annotator 2 covers < 50% of the tool's signing time -> "skipped big parts"
SIGNER_MAP = os.path.join(os.path.dirname(DECISIONS), "signer_map.csv")
NAME_PAIRS = os.path.join(os.path.dirname(DECISIONS), "name_pairs.csv")
ROLES = {"person", "several", "interpreter_for", "unnamed_interpreter", "context_clip", "drop"}


def read_signer_map(path):
    """Names from review section A. Returns ({(video, label): (person, role)} for whole labels,
    {(video, lines): (person, role)} for single-unit fixes, {(video, person): role})."""
    labels, lines, roles = {}, {}, {}
    if not path or not os.path.exists(path):
        return labels, lines, roles
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v, role = r["video"].strip(), (r.get("role") or "person").strip()
            if role not in ROLES:
                sys.exit(f"unknown role {role!r} in {path} ({v}, {r['label']})")
            hit = (r["person"].strip(), role)
            if (r.get("lines") or "").strip():          # one unit only: its role stays with that unit
                lines[(v, r["lines"].strip())] = hit
            else:
                labels[(v, r["label"].strip())] = hit
                roles[(v, hit[0])] = role
    return labels, lines, roles


def read_decisions(path):
    """Per-video decisions made with the user (decisions/video_decisions.csv), e.g.
    use_tool_only = annotator 2's file is set aside for this video."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = {r["video"].strip(): r["decision"].strip() for r in csv.DictReader(f) if r.get("video")}
    bad = {v: d for v, d in rows.items() if d not in KNOWN_DECISIONS}
    if bad:
        sys.exit(f"unknown decision(s) in {path}: {bad}")
    return rows


def read_name_pairs(path):
    """Review N answers: {(video, tool label, annotator-2 label): (person, role)}."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            role = (r.get("role") or "person").strip()
            if role not in ROLES:
                sys.exit(f"unknown role {role!r} in {path} ({r['video']})")
            out[(r["video"].strip(), r["tool_label"].strip(), r["a2_label"].strip())] = (r["person"].strip(), role)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann2_dir", required=True)
    ap.add_argument("--tool_dir")
    ap.add_argument("--transcript_dir", help="ignored: annotation-first, transcripts are not used")
    ap.add_argument("--out_dir", default="merged")
    ap.add_argument("--decisions", default=DECISIONS, help="per-video decisions (default: the repo's file)")
    ap.add_argument("--signer_map", default=SIGNER_MAP, help="names from review section A (default: the repo's file)")
    ap.add_argument("--name_pairs", default=NAME_PAIRS, help="names from review section N (default: the repo's file)")
    a = ap.parse_args()
    if a.transcript_dir:
        print("note: --transcript_dir is ignored (annotation-first: only the annotations are used)")
    A, T = video_ids(a.ann2_dir, ANN_PATTERN), video_ids(a.tool_dir, TOOL_PATTERN)
    if not (A or T):
        sys.exit("no annotation files found")
    os.makedirs(a.out_dir, exist_ok=True)
    decisions = read_decisions(a.decisions)
    label_map, line_map, roles = read_signer_map(a.signer_map)
    pair_map = read_name_pairs(a.name_pairs)
    for (v, _, _), (person, role) in pair_map.items():
        roles.setdefault((v, person), role)

    rows, inv, notes = [], [], []
    for vid in sorted(set(A) | set(T)):
        kinds = tool_kinds(T[vid]) if vid in T else Counter()
        tool_path = T.get(vid) if kinds.get("signed") else None
        if vid in T and not tool_path:
            notes.append(f"{vid}: tool file has no 'signed' rows (annotation_type values: {dict(kinds)})")
        if vid not in A and not tool_path:              # keep it visible instead of dropping it
            inv.append(dict(video=vid, kind="no_usable_annotation", has_ann2=False, has_tool=True,
                            turns=0, confirmed=0, plausible=0, suspicious=0,
                            from_annotator2=0, from_tool=0, decision=decisions.get(vid, ""), ann2_coverage=""))
            continue
        ann2_path = A.get(vid)
        if decisions.get(vid) == "use_tool_only" and tool_path:
            ann2_path = None
            notes.append(f"{vid}: decision use_tool_only -> annotator 2's file set aside")
        out, kind = merge_video(vid, ann2_path, tool_path, label_map, pair_map,
                                inside_rule=decisions.get(vid) != "no_inside_rule")
        if not out:
            notes.append(f"{vid}: tool rows are marked 'signed' but have no start/end times -> 0 turns")
        new = [to_row(x) for x in out]
        for r in new:
            fix = line_map.get((vid, r["lines"]))
            if fix:
                r["signer"] = fix[0]
                r["reasons"] = "; ".join(filter(None, [r["reasons"], "signer fixed in review"]))
            r["signer_role"] = fix[1] if fix else roles.get((vid, r["signer"]), "")
            r["memory_only"] = "yes" if decisions.get(vid) == "memory_only" else ""
            if r["plausible_kind"] == "disputed" and int(r["words"] or 0) <= SHORT_DISPUTED_WORDS:
                r["reasons"] = "; ".join(filter(None, [r["reasons"], "short disputed unit: annotator 2's "
                                                       "version accepted (rule 2026-12-09)"]))
        dropped = [r for r in new if r["signer_role"] == "drop"]
        if dropped:
            notes.append(f"{vid}: {len(dropped)} unit(s) removed (signer map role 'drop')")
            new = [r for r in new if r["signer_role"] != "drop"]
        rows += new
        c = Counter(x["confidence"] for x in out)
        s = Counter(x["source"] for x in out)
        inv.append(dict(video=vid, kind=kind, has_ann2=vid in A, has_tool=vid in T,
                        turns=len(out), confirmed=c["confirmed"],
                        plausible=c["plausible"], suspicious=c["suspicious"],
                        from_annotator2=s["annotator2"], from_tool=s["tool"], decision=decisions.get(vid, ""),
                        ann2_coverage=out[0].get("ann2_coverage", "") if out else ""))

    with open(os.path.join(a.out_dir, "turns_merged.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out_dir, "inventory.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv[0].keys())); w.writeheader(); w.writerows(inv)

    k, c, s = Counter(v["kind"] for v in inv), Counter(r["confidence"] for r in rows), \
        Counter(r["source"] for r in rows)
    switched = sum("annotator2 failed" in r["reasons"] for r in rows)
    filled = sum("annotator2 skipped" in r["reasons"] for r in rows)
    L = [f"Videos: {len(inv)}  (both: {k['both']}, annotator 2 only: {k['ann2_only']}, "
         f"tool only: {k['tool_only']}, no usable annotation: {k['no_usable_annotation']})",
         f"Turns: {len(rows)}  (from annotator 2: {s['annotator2']}, from tool: {s['tool']})",
         f"  tool used because annotator 2 skipped the line: {filled}",
         f"  tool used because annotator 2's turn failed a check: {switched}",
         f"Confidence: confirmed {c['confirmed']}, plausible {c['plausible']}, "
         f"suspicious {c['suspicious']} "
         f"(plausible: single source {sum(r['plausible_kind'] == 'single_source' for r in rows)}, "
         f"disputed {sum(r['plausible_kind'] == 'disputed' for r in rows)}, "
         f"tool only in a shared video, to review {sum(r['plausible_kind'] == 'tool_only' for r in rows)})",
         f"Annotator 2 covers < {PARTIAL_COVERAGE:.0%} of the tool's signing time (tool-only lines kept "
         f"as single source, no card): " + ", ".join(f"{r['video']} ({float(r['ann2_coverage']):.0%})" for r in inv
                                                     if r["kind"] == "both" and r["ann2_coverage"] != ""
                                                     and float(r["ann2_coverage"]) < PARTIAL_COVERAGE),
         f"Signer roles from review A: " + ", ".join(f"{k} {v}" for k, v in sorted(
             Counter(r["signer_role"] for r in rows if r["signer_role"]).items())),
         f"  annotator-2 blank signer filled from the tool: "
         f"{sum('signer filled from tool' in r['reasons'] for r in rows)}"]
    if notes:
        L += ["", "Notes:"] + [f"  {n}" for n in notes]
    rep = "\n".join(L)
    with open(os.path.join(a.out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(rep + "\n")
    print(rep)


if __name__ == "__main__":
    main()
