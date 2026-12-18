"""RQ2-C: the six per-turn phenomenon tags (plan §1, decided 2026-11-23), labelled by code on every unit, plus a check
sheet for the three visual tags on test targets (the user watches each clip: yes / no; no ASL needed).

Tags (code, English side and timestamps only):
  overlaps_partner     the unit overlaps a partner unit in time (dataset column)
  backchannel          the annotation marks it as a likely back-channel (dataset column)
  answers_partner      the partner's previous unit ends with a question mark
  fingerspelling_guess a word that is an acronym (NAD, ASL), a name (capitalised, not sentence-initial), or a word never
                       seen in the training references             -> visual check
  reuses_candidate     a content word (lemma) also in the partner's previous turn          -> visual check: the two clips
                       side by side, "same hand movement or not"
  pointing_guess       he / she / they / there / here / this / that ... in the English     -> visual check

  python data/make_tags.py [--dataset dataset/dyadasl_v1.1.csv] [--train_list data-bin/dyadasl/lists/dyadasl_v1.1_train.jsonl]
                           [--out_dir data-bin/dyadasl/tags]
-> tags.csv (every unit) and check_sheet_test.csv (test targets; fill the *_check columns with yes / no).
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data.build_lists import unit_id  # noqa: E402
from eval.analyses import STOP, lemma, words  # noqa: E402

POINTING = set("he she they him her them his hers their theirs there here this that these those".split())
NOT_NAME = {"deaf"}                                        # capitalised by convention (Deaf), a sign, not spelled
TAGS = ["overlaps_partner", "backchannel", "answers_partner", "fingerspelling_guess", "reuses_candidate",
        "pointing_guess"]
VISUAL = ["fingerspelling", "reuses", "pointing"]          # checked by the user on test targets


def truthy(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def train_vocab(path):
    vocab = defaultdict(int)
    if path and os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            if l.strip():
                for w, *_ in words(json.loads(l)["text"]):
                    vocab[lemma(w)] += 1
    return vocab


def content_lemmas(text):
    return {lemma(w) for w, *_ in words(text) if w.lower() not in STOP and len(w) >= 3}


def fingerspelling_words(text, vocab):
    out = []
    for w, _, _, initial in words(text):
        lw = w.lower()
        if len(w) >= 2 and w.isupper() and w.isalpha():
            out.append(w)                                      # acronym
        elif w[0].isupper() and not initial and lw not in STOP and lw not in NOT_NAME and len(lw) >= 3:
            out.append(w)                                      # name
        elif vocab and lw not in STOP and lw not in NOT_NAME and len(lw) >= 3 and vocab.get(lemma(w), 0) == 0:
            out.append(w)                                      # never in the training references
    return out


def tag_units(rows, vocab):
    """rows: dataset rows of one or more videos -> {unit id: tag dict}"""
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)
    out = {}
    for vid, us in by_video.items():
        us = sorted(us, key=lambda r: (float(r["start"]), float(r["end"])))
        for r in us:
            s = float(r["start"])
            prev = [p for p in us if p["signer"] != r["signer"] and float(p["end"]) <= s]
            last = max(prev, key=lambda p: float(p["end"])) if prev else None
            # the partner's previous turn = all its units with that unit's turn id
            prev_turn = [p for p in prev if last is not None and p["turn_id"] == last["turn_id"]]
            shared_l = content_lemmas(r["text"]) & set().union(*(content_lemmas(p["text"]) for p in prev_turn)) \
                if prev_turn else set()
            shared = sorted({w for w, *_ in words(r["text"]) if lemma(w) in shared_l}, key=str.lower)   # as written
            fs = fingerspelling_words(r["text"], vocab)
            pt = sorted({w.lower() for w, *_ in words(r["text"]) if w.lower() in POINTING})
            out[unit_id(vid, r["lines"])] = dict(
                id=unit_id(vid, r["lines"]), video=vid, split=r["split"], target=r["target"], signer=r["signer"],
                start=r["start"], end=r["end"], text=r["text"],
                overlaps_partner=int(truthy(r.get("overlaps_partner"))),
                backchannel=int(truthy(r.get("likely_backchannel"))),
                answers_partner=int(last is not None and last["text"].strip().endswith("?")),
                fingerspelling_guess=int(bool(fs)), fingerspelling_words=" ".join(fs),
                reuses_candidate=int(bool(shared)), reuses_words=" ".join(shared),
                reuses_partner_units=" ".join(unit_id(vid, p["lines"]) for p in prev_turn) if shared else "",
                pointing_guess=int(bool(pt)), pointing_words=" ".join(pt))
    return out


FIELDS = ["id", "video", "split", "target", "signer", "start", "end", "text"] + TAGS[:3] + \
    ["fingerspelling_guess", "fingerspelling_words", "reuses_candidate", "reuses_words", "reuses_partner_units",
     "pointing_guess", "pointing_words"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv")
    ap.add_argument("--train_list", default="data-bin/dyadasl/lists/dyadasl_v1.1_train.jsonl",
                    help="training references (word frequencies for the 'never seen' fingerspelling guess)")
    ap.add_argument("--test_list", default="data-bin/dyadasl/lists/dyadasl_v1.1_test.jsonl",
                    help="the check sheet covers the test targets in this list (the ones that are scored)")
    ap.add_argument("--out_dir", default="data-bin/dyadasl/tags")
    a = ap.parse_args(argv)
    rows = [r for r in csv.DictReader(open(a.dataset, encoding="utf-8")) if r.get("text", "").strip()]
    vocab = train_vocab(a.train_list)
    if not vocab:
        print(f"note: no training list at {a.train_list}: the 'never seen' part of the fingerspelling guess is off")
    tags = tag_units(rows, vocab)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "tags.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(tags.values())
    test = [t for t in tags.values() if t["split"] == "test" and t["target"] == "yes"]
    if a.test_list and os.path.exists(a.test_list):
        keep = {json.loads(l)["id"] for l in open(a.test_list, encoding="utf-8") if l.strip()}
        test = [t for t in test if t["id"] in keep]
    else:
        print(f"note: no test list at {a.test_list}: the check sheet covers every test target of the dataset")
    sheet = os.path.join(a.out_dir, "check_sheet_test.csv")
    if os.path.exists(sheet):
        print(f"{sheet} exists (it may hold your answers): not overwritten")
    else:
        with open(sheet, "w", newline="", encoding="utf-8") as f:
            cols = ["id", "video", "start", "end", "text", "pointing_words", "fingerspelling_words", "reuses_words",
                    "reuses_partner_units"] + [f"{v}_check" for v in VISUAL]
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for t in test:
                w.writerow({**{k: t[k] for k in cols if k in t}, "pointing_check": "", "fingerspelling_check": "",
                            "reuses_check": "" if t["reuses_candidate"] else "n/a"})
    print(f"{len(tags)} units tagged -> {a.out_dir}/tags.csv")
    for k in TAGS:
        n_all = sum(t[k] for t in tags.values())
        n_test = sum(t[k] for t in test)
        print(f"  {k:22s} {n_all:5d} units ({n_test} of {len(test)} test targets)")
    print(f"check sheet: {sheet} ({len(test)} test targets; reuses only where there is a candidate)")


if __name__ == "__main__":
    main()
