"""Clean the transcript pages saved by fetch_transcripts.py so they can be given to the tool.

For every  OUT_DIR/VIDEO/page.txt  this writes, in the same folder:
  page_clean.txt    the transcript paragraphs only (speaker labels and [image]/(clip) notes kept:
                    they belong to the transcript and the tool marks them not_signed itself)
  page_removed.txt  every dropped paragraph with the reason, so you can check nothing real was lost

What is dropped:
  - website text anywhere: links, e-mail addresses, date-only lines, and short lines without a
    full stop that start with share/like/follow/subscribe/donate, "Previous"/"Next" or a footer
    word (Hours, About, Contact, Policies). A sentence like "Next question." is kept.
  - short paragraphs (4 words or fewer, no ":" and no brackets) at the very start or very end,
    e.g. the category "DEAF NEWS" or the author name under the article. Short lines in the middle,
    like "Yes.", are kept.

Usage:  python data/clean_pages.py --out_dir fetched/            (all videos that have page.txt)
        python data/clean_pages.py --out_dir fetched/ --videos PBeRHoWjfT4 TEtXBqFBwYk
"""
import argparse
import os
import re

SITE_WORDS = re.compile(
    r"^(share|facebook|twitter|instagram|tiktok|youtube|linkedin|pinterest|email|e-mail|subscribe|"
    r"follow|donate|shop|cart|hours|about|contact|policies|previous|next|newsletter|"
    r"sign up|copyright|all rights reserved|©|\d+ likes?|like this|we've moved)\b", re.I)
MONTHS = r"(january|february|march|april|may|june|july|august|september|october|november|december)"
DATE_ONLY = re.compile(rf"^{MONTHS}\s+\d{{1,2}},?\s+\d{{4}}$", re.I)


def site_text(p):
    """Reason string if the paragraph is website text, else ''."""
    t = p.strip()
    tl = t.lower()
    if re.search(r"https?://|www\.|\S+@\S+\.\w+", tl):
        return "link or e-mail"
    if DATE_ONLY.match(t):
        return "date"
    if SITE_WORDS.match(tl) and len(t.split()) <= 12 and not t.endswith((".", "!", "?", '"')):
        return "website text"
    return ""


def short_edge(p):
    t = p.strip()
    return len(t.split()) <= 4 and ":" not in t and not t.startswith(("[", "("))


def clean(paras):
    """paras -> (kept, removed) where removed is [(index, paragraph, reason)]."""
    reasons = {i: site_text(p) for i, p in enumerate(paras)}
    rest = [i for i in range(len(paras)) if not reasons[i]]
    while rest and short_edge(paras[rest[0]]):           # trim the start
        reasons[rest.pop(0)] = "short line at start"
    while rest and short_edge(paras[rest[-1]]):          # trim the end
        reasons[rest.pop()] = "short line at end"
    kept = [paras[i] for i in rest]
    removed = [(i, paras[i], reasons[i]) for i in range(len(paras)) if reasons[i]]
    return kept, removed


def clean_video(folder):
    path = os.path.join(folder, "page.txt")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        paras = [l.strip() for l in f.read().split("\n") if l.strip()]
    kept, removed = clean(paras)
    with open(os.path.join(folder, "page_clean.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + ("\n" if kept else ""))
    with open(os.path.join(folder, "page_removed.txt"), "w", encoding="utf-8") as f:
        for i, p, why in removed:
            f.write(f"[paragraph {i + 1}] ({why}) {p}\n")
    return len(paras), len(kept), len(removed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="fetched", help="the folder fetch_transcripts.py wrote")
    ap.add_argument("--videos", nargs="*", default=[])
    a = ap.parse_args()
    vids = a.videos or sorted(v for v in os.listdir(a.out_dir)
                              if os.path.exists(os.path.join(a.out_dir, v, "page.txt")))
    for v in vids:
        r = clean_video(os.path.join(a.out_dir, v))
        if r is None:
            print(f"{v}: no page.txt")
        else:
            print(f"{v}: {r[0]} paragraphs -> kept {r[1]}, removed {r[2]} (see page_removed.txt)")


if __name__ == "__main__":
    main()
