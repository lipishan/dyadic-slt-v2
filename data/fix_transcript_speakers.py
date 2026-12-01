#!/usr/bin/env python3
"""Fix speaker labels in the transcripts: unlabeled paragraphs continue the previous speaker.

The problem (found by the user in 1HLIHVfPiWE, 2026-12-01): in the source transcripts only
the FIRST paragraph of an answer carries the speaker's name. The old transcript builder gave
every unlabeled paragraph to the host, so a guest's 2nd/3rd paragraph was labeled as the host.
Example: line 5 "There are many ways to be deaf here at RIT/NTID..." is Caroline Solomon
continuing her answer, but was labeled Alex.

Rule used here, line by line:
  1. speaker_raw is set (the source named the speaker)        -> keep that speaker
  2. the text starts with a known speaker's name ("DAILY MOTH (ALEX): ...", "Liz: ...")
                                                                 -> that speaker
  3. a "Name:" line on its own                                 -> names the next line
  4. not signed (image, link, separator ...)                   -> no speaker change
  5. otherwise (an unlabeled paragraph):
       - a new section starts (e.g. interview -> outro)        -> the host
       - else                                                   -> the previous speaker
Original labels are kept as `speaker_orig`; changed lines get `speaker_fix` = the reason.
Transcripts are written to a NEW folder; the originals are not touched.

  python data/fix_transcript_speakers.py --transcript_dir TR_DIR --out_dir TR_FIXED_DIR
Then use TR_FIXED_DIR as --transcript_dir for the merge and the review page.
"""
import argparse
import copy
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_annotations import same_person, speaker_header, unsignable  # noqa: E402

PREFIX = re.compile(r"^\s*(?:transcript:\s*)?([^:\n]{1,60}?)\s*:\s+", re.I)


def prefix_speaker(text, speakers):
    m = PREFIX.match(text or "")
    if not m:
        return None
    name = m.group(1)
    hits = [s for s in speakers if same_person(name, s)]
    return hits[0] if len(hits) == 1 else None


def fix_turns(data):
    """Return (fixed copy of the transcript dict, list of (line, old, new, reason))."""
    d = copy.deepcopy(data)
    turns = d["turns"]
    speakers = [s for s in (d.get("speakers") or {})] or sorted({t.get("speaker") for t in turns if t.get("speaker")})
    host = next((s for s, v in (d.get("speakers") or {}).items() if (v or {}).get("role") == "host"), None)
    changes, prev, prev_section, next_from_header = [], None, None, None
    for i, t in enumerate(turns, 1):
        text, old = t.get("text") or "", t.get("speaker")
        head = speaker_header(text)
        if head:                                            # 3. "Name:" line -> next line
            hit = [s for s in speakers if same_person(head, s)]
            next_from_header = hit[0] if len(hit) == 1 else None
            continue
        if unsignable(text):                                # 4. not signed: no speaker change
            continue
        section = t.get("section")
        if t.get("speaker_raw"):                            # 1. named by the source
            new, why = old, None
        elif prefix_speaker(text, speakers):                # 2. "Name: ..." at the start
            new, why = prefix_speaker(text, speakers), "name at start of text"
        elif next_from_header:
            new, why = next_from_header, "name on the line above"
        elif prev is None or (prev_section is not None and section != prev_section):
            new, why = host or old, "new section starts -> host"     # 5a
        else:
            new, why = prev, "unlabeled paragraph continues previous speaker"   # 5b
        next_from_header = None
        if new != old:
            t["speaker_orig"], t["speaker"], t["speaker_fix"] = old, new, why
            changes.append((i, old, new, why))
        prev, prev_section = new, section
    return d, changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    if os.path.abspath(a.out_dir) == os.path.abspath(a.transcript_dir):
        sys.exit("--out_dir must be a different folder; the original transcripts are kept as they are")
    os.makedirs(a.out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(a.transcript_dir, "*.transcript.json")))
    if not paths:
        sys.exit("no *.transcript.json files found")
    total, videos, log = 0, 0, []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        fixed, ch = fix_turns(data)
        with open(os.path.join(a.out_dir, os.path.basename(p)), "w", encoding="utf-8") as f:
            json.dump(fixed, f, ensure_ascii=False, indent=1)
        vid = os.path.basename(p).split(".transcript.json")[0]
        real = [c for c in ch if c[1] is not None]           # relabeled (not just filled in)
        if real:
            videos += 1
            total += len(real)
            log.append(f"{vid}: " + "; ".join(f"line {i} {o} -> {n}" for i, o, n, _ in real))
    with open(os.path.join(a.out_dir, "speaker_fixes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"{len(paths)} transcripts; {total} lines relabeled in {videos} videos "
          f"(details in {os.path.join(a.out_dir, 'speaker_fixes.txt')})")
    for line in log[:15]:
        print("  " + line)


if __name__ == "__main__":
    main()
