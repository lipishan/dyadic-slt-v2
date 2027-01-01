"""Dataset statistics for the paper (user, 2026-12-31): the four tables, from the data the models use.

Segments = the translation segments of the lists in --data_config (the lists every run trains and tests on) that have
stream files in its features index: train 2,239 / valid 317 / test 730. Nothing else is counted as a segment.

Definitions (one place, so the tables agree with each other and with the analyses):
  conversation    one video
  turn            all segments of one signer in one turn of the annotation (video, turn_id, signer) = the unit scored
                  on the test set (one output per turn, eval/join_turns.py). A partner's back-channel inside another
                  signer's turn is therefore its own turn. The number of annotated turns (video, turn_id, where such a
                  back-channel stays inside the turn it interrupts) is printed as well.
  multi-segment   a turn with 2 or more segments
  duration        sum of the segments' lengths (end - start); a turn's duration = the sum over its segments
  words           [A-Za-z0-9']+ in the English (eval/analyses.words); vocabulary = distinct words in lower case
  preceding turns per segment: the earlier turns in its memory list (dist >= 1); the earlier segments of the same turn
                  (dist 0) are not counted
  question / overlap / back-channel   data/make_tags.py tags on the turn: answers_partner of its FIRST segment (the
                  partner's previous unit ends with "?"); overlaps_partner / backchannel of ANY of its segments
  signer          a PERSON, not a label: the labels are mapped to person ids with signer_names.csv, as the split
                  (make_split.py) does ("Renca Dunn" = "RENCA DUNN" = Renca); labels for several people ("Claudia and
                  Isidore", "All") are not counted as signers. Hosts / guests / other participants are counted over
                  the signers of the segments.
  recurrence      words of the turn's English that are content words or names by eval/analyses.corrected_kind (the
                  corrected names the paper uses) and whose lemma appears in a PRECEDING turn (dist >= 1) of the memory
                  list; repeats only inside the current turn do not count. Each occurrence is counted. Who said it
                  before: the earlier turns holding the lemma are all self, all partner, or both.

  python data/dataset_stats.py
"""
import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data.build_lists import unit_id  # noqa: E402
from data.make_tags import tag_units  # noqa: E402
from eval.analyses import WORD, corrected_kind, lemma, words  # noqa: E402
from data.signer_names import SEVERAL, read_names  # noqa: E402
from model.data import read_index  # noqa: E402

SPLITS = ("train", "valid", "test")
NOT_PERSON = {"interpreter_for", "unnamed_interpreter", "several", "context_clip"}


def person_of(names_rows, missing=None):
    """signer_names.csv rows -> person(video, label): a per-video person id where the row lists videos, else the
    label's single id. A label that is not in the table (the table was made from the merged annotations, before the
    review edits gave some signers new spellings) is matched by its written form ignoring upper / lower case and spaces
    ("Arturo Ruvalcaba" = "ARTURO RUVALCABA"); if that fails it is one person per written form, in every video.
    Labels not in the table are collected in `missing` (label -> what it was matched to)."""
    from data.check_annotations import norm
    pid, by_norm = {}, {}
    for r in names_rows:
        pid.setdefault(r["name"], {})
        for v in (r.get("videos") or "").split() or ["*"]:
            pid[r["name"]][v] = r["person_id"]
        by_norm.setdefault(norm(r["name"]), r["name"])

    def person(video, name):
        m = pid.get(name)
        if m is None:
            twin = by_norm.get(norm(name))
            m = pid.get(twin, {}) if twin else {}
            if missing is not None:
                missing[name] = twin or "(new person)"
        return m.get(video) or m.get("*") or (next(iter(m.values())) if m else norm(name))
    return person


def signer_set(items, person):
    """distinct persons among the segments' signers; labels for several people are left out"""
    return {person(it["video"], it["signer"]) for it in items if it["signer"] and not SEVERAL.search(it["signer"])}


def segments(items, index):
    """list items -> (kept items, dropped ids): kept = the segment has stream files"""
    keep = [it for it in items if it["id"] in index]
    return keep, [it["id"] for it in items if it["id"] not in index]


def turns_of(items):
    """items of one split -> {(video, turn_id, signer): [items in time order]}"""
    out = defaultdict(list)
    for it in sorted(items, key=lambda r: (r["video"], r["start"])):
        out[(it["video"], str(it["turn_id"]), it["signer"])].append(it)
    return out


def n_words(text):
    return len(WORD.findall(text or ""))


def preceding(item):
    return [h for h in item.get("history", []) if h.get("dist", 0) >= 1 and not h.get("same_turn")]


def recurrence(turn_items, units, names, lower):
    """one turn -> (content occurrences [(recurring?, place)], name occurrences [...]) with place self / partner /
    both / None, from the turn's preceding turns (the same for all its segments)."""
    lemmas_of = []                                          # (rel, lemma set) per preceding turn
    for h in preceding(turn_items[0]):
        ls = set()
        for u in h["units"]:
            ls |= {lemma(w) for w, *_ in words(units.get(u, {}).get("text", ""))}
        lemmas_of.append((h.get("rel"), ls))
    out = {"content": [], "name": []}
    for it in turn_items:
        for w, _, _, initial in words(it["text"]):
            kind = corrected_kind(w, initial, names, lower)
            if kind is None:
                continue
            rels = {r for r, ls in lemmas_of if lemma(w) in ls}
            place = None if not rels else ("both" if len(rels) > 1 else ("self" if rels == {"self"} else "partner"))
            out[kind].append(place)
    return out


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def split_stats(items, units, tags, names, lower, person=None):
    T = turns_of(items)
    conv = {it["video"] for it in items}
    annotated = {(it["video"], str(it["turn_id"])) for it in items}
    prec = [len(preceding(it)) for it in items]
    dur = {k: sum(i["end"] - i["start"] for i in v) for k, v in T.items()}
    wpt = {k: sum(n_words(i["text"]) for i in v) for k, v in T.items()}
    q = sum(tags.get(v[0]["id"], {}).get("answers_partner", 0) for v in T.values())
    ov = sum(any(tags.get(i["id"], {}).get("overlaps_partner", 0) for i in v) for v in T.values())
    bc = sum(any(tags.get(i["id"], {}).get("backchannel", 0) for i in v) for v in T.values())
    rec = {k: recurrence(v, units, names, lower) for k, v in T.items()}
    content = [p for r in rec.values() for p in r["content"] if p is not None]
    vocab = {w.lower() for it in items for w in WORD.findall(it["text"])}
    missing_tags = sum(it["id"] not in tags for it in items)
    return dict(
        conversations=len(conv), signers=len(signer_set(items, person or (lambda v, n: n))), turns=len(T),
        annotated_turns=len(annotated), multi=sum(len(v) > 1 for v in T.values()), segments=len(items),
        hours=sum(it["end"] - it["start"] for it in items) / 3600, words=sum(n_words(it["text"]) for it in items),
        vocab=len(vocab), mean_turns=len(T) / max(len(conv), 1),
        median_prec=statistics.median(prec) if prec else float("nan"), max_prec=max(prec) if prec else 0,
        median_dur=statistics.median(dur.values()) if dur else float("nan"),
        median_wpt=statistics.median(wpt.values()) if wpt else float("nan"),
        q=pct(q, len(T)), overlap=pct(ov, len(T)), backchannel=pct(bc, len(T)),
        rec_content=pct(sum(any(p is not None for p in r["content"]) for r in rec.values()), len(T)),
        rec_name=pct(sum(any(p is not None for p in r["name"]) for r in rec.values()), len(T)),
        n_rec_content=len(content),
        self_only=pct(content.count("self"), len(content)), partner_only=pct(content.count("partner"), len(content)),
        both=pct(content.count("both"), len(content)), missing_tags=missing_tags)


def people(items, rows, hosts, person):
    """hosts / guests / other participants among the PERSONS who sign the segments. other = a person whose labels
    carry a non-guest role (interpreter, context clip); labels for several people are not persons.
    -> host, guest, other ({person: set of labels}), several-people labels"""
    role = {unit_id(r["video"], r["lines"]): r.get("signer_role", "") for r in rows}
    labels, roles, groups = defaultdict(set), defaultdict(set), set()
    for it in items:
        if not it["signer"]:
            continue
        if SEVERAL.search(it["signer"]):
            groups.add(it["signer"])
            continue
        p = person(it["video"], it["signer"])
        labels[p].add(it["signer"])
        roles[p].add(role.get(it["id"], ""))
    host = {p: labels[p] for p in labels if p in hosts}
    other = {p: labels[p] for p in labels if p not in hosts and roles[p] & NOT_PERSON}
    guest = {p: labels[p] for p in labels if p not in host and p not in other}
    return host, guest, other, groups


def durations(rows, keep_videos):
    """per conversation: annotated span (first start to last end of all its annotated units), minutes"""
    span = defaultdict(lambda: [float("inf"), 0.0])
    for r in rows:
        if r["video"] in keep_videos:
            span[r["video"]][0] = min(span[r["video"]][0], float(r["start"]))
            span[r["video"]][1] = max(span[r["video"]][1], float(r["end"]))
    return [(e - s) / 60 for s, e in span.values()]


ROWS1 = [("Conversations", "conversations", "{:d}"), ("Unique signers", "signers", "{:d}"),
         ("Conversational turns", "turns", "{:,d}"), ("  annotated turns (back-channel inside another's turn)",
                                                       "annotated_turns", "{:,d}"),
         ("Multi-segment turns", "multi", "{:,d}"), ("Translation segments", "segments", "{:,d}"),
         ("Duration (hours)", "hours", "{:.2f}"), ("English words", "words", "{:,d}"),
         ("English vocabulary size", "vocab", "{:,d}")]
ROWS2 = [("Mean turns per conversation", "mean_turns", "{:.1f}"), ("Median preceding turns", "median_prec", "{:g}"),
         ("Maximum preceding turns", "max_prec", "{:d}"), ("Median turn duration (seconds)", "median_dur", "{:.1f}"),
         ("Median English words per turn", "median_wpt", "{:g}"), ("Responses to questions (%)", "q", "{:.1f}"),
         ("Overlapping signing (%)", "overlap", "{:.1f}"), ("Backchannels (%)", "backchannel", "{:.1f}")]
ROWS3 = [("Turns containing recurring content words (%)", "rec_content", "{:.1f}"),
         ("Turns containing recurring names (%)", "rec_name", "{:.1f}"),
         ("  recurring content-word occurrences (count)", "n_rec_content", "{:,d}"),
         ("Recurring content words previously mentioned by the same signer only (%)", "self_only", "{:.1f}"),
         ("Recurring content words previously mentioned by the partner only (%)", "partner_only", "{:.1f}"),
         ("Recurring content words previously mentioned by both signers (%)", "both", "{:.1f}")]


def table(title, rows, st):
    out = [f"\n### {title}\n", "| Statistic | Train | Dev | Test | Total |", "|---|---:|---:|---:|---:|"]
    for name, key, fmt in rows:
        out.append(f"| {name} | " + " | ".join(fmt.format(st[s][key]) for s in SPLITS + ("total",)) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_config", default="configs/data_dyadic.yaml")
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv")
    ap.add_argument("--split_meta", default="splits/dyadic_split_v1.meta.json", help="hosts of the split")
    ap.add_argument("--names", default="data-bin/dyadasl/annotations/signer_names.csv",
                    help="signer label -> person id (the table the split used)")
    a = ap.parse_args(argv)
    if not os.path.exists(a.names):
        raise SystemExit(f"{a.names} not found: give the signer_names.csv the split used with --names")
    names_rows = read_names(a.names)
    missing = {}
    person = person_of(names_rows, missing)
    unchecked = sorted({r["name"] for r in names_rows if r.get("status") and r["status"] != "auto"})
    d = yaml.safe_load(open(a.data_config))["data"]
    index = read_index(d["features"])
    units = {r["id"]: r for r in csv.DictReader(open(d["units"], encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(a.dataset, encoding="utf-8")) if r.get("text", "").strip()]
    tags = tag_units(rows, {})
    names = {w.lower() for u in units.values() for w in WORD.findall(u.get("signer", "")) if len(w) >= 3}
    lower = {w for u in units.values() for w, *_ in words(u.get("text", "")) if w == w.lower()}
    items = {}
    for s in SPLITS:
        raw = [json.loads(l) for l in open(d[s], encoding="utf-8") if l.strip()]
        items[s], dropped = segments(raw, index)
        print(f"{s}: {len(raw)} segments in the list, {len(dropped)} without stream files left out"
              + (f" ({', '.join(dropped)})" if dropped else "") + f" -> {len(items[s])}", flush=True)
    st = {s: split_stats(items[s], units, tags, names, lower, person) for s in SPLITS}
    every = [i for s in SPLITS for i in items[s]]
    st["total"] = split_stats(every, units, tags, names, lower, person)
    print(table("1. Dataset statistics", ROWS1, st))
    print(table("2. Conversational properties", ROWS2, st))
    print(table("3. Lexical recurrence", ROWS3, st))
    if any(st[s]["missing_tags"] for s in SPLITS):
        print(f"\nnote: segments without a tag row: " + ", ".join(f"{s} {st[s]['missing_tags']}" for s in SPLITS))

    hosts = set(json.load(open(a.split_meta)).get("hosts", []))
    vids = {i["video"] for s in SPLITS for i in items[s]}
    host, guest, other, groups = people(every, rows, hosts, person)
    mins = durations(rows, vids)
    print("\n### 4. Additional information (from the data; topics, format and collection period are not in it)\n")
    print("| Property | Value |\n|---|---|")
    print(f"| Number of distinct hosts | {len(host)} ({', '.join(sorted(host))}) |")
    print(f"| Number of distinct guests | {len(guest)} |")
    print(f"| Number of additional participants | {len(other)} (interpreters, people in context clips) |")
    print(f"| Average interview duration | mean {statistics.mean(mins):.1f} min, median {statistics.median(mins):.1f} "
          f"min (first to last annotated unit, {len(mins)} conversations) |")
    print("| Interview topics | not in the data |\n| Interview format | not in the data |\n"
          "| Collection period | not in the data |")
    print("\nPersons and the labels they sign under (check):")
    for kind, grp in (("host", host), ("other", other), ("guest", guest)):
        for p in sorted(grp):
            print(f"  {kind:5s}  {p}  <- {' | '.join(sorted(grp[p]))}")
    print(f"\nRows of {os.path.basename(a.names)} that it cannot read (no name, person id or videos): see the "
          f"'warning' lines at the top; their line number is the line in that file (line 1 = the header).")
    print(f"\nLabels for several people, not counted as signers ({len(groups)}): {' | '.join(sorted(groups))}")
    print(f"\nLabels not in {os.path.basename(a.names)} ({len(missing)}), matched by their written form:")
    for lab in sorted(missing):
        print(f"  {lab}  ->  {missing[lab]}")
    used = {it['signer'] for it in every}
    todo = [n for n in unchecked if n in used]
    print(f"Labels whose person id in {os.path.basename(a.names)} is not marked 'auto' (to confirm): "
          f"{len(todo)}" + (f": {' | '.join(todo)}" if todo else ""))
    print(f"\nTurns = (video, turn_id, signer), the unit scored on test; test {st['test']['turns']} turns, "
          f"{st['test']['annotated_turns']} annotated turns.", flush=True)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
