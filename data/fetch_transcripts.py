#!/usr/bin/env python3
"""Fetch candidate transcripts for videos from YouTube and compare them with the current ones.

Many current transcripts do not match their video (e.g. the video was cut, or the wrong text
was taken). For each video this script collects up to three candidates:
  captions   English YouTube captions (uploaded ones preferred, else automatic), with times
  pinned     the pinned comment (the channel often posts the transcript there)
  page       the transcript page linked in the video description (e.g. dailymoth.com/blog/...)
and compares each candidate with the current transcript.

  pip install yt-dlp            (no admin rights needed)
  python data/fetch_transcripts.py --videos VIDEO_ID [VIDEO_ID ...] \
      --current_dir TR_DIR --out_dir fetched/
  (or --videos_file list.txt, one id per line)

Outputs:
  fetched/VIDEO_ID/description.txt     the video description
  fetched/VIDEO_ID/captions.json       [{start, end, text}] in seconds, if captions exist
  fetched/VIDEO_ID/captions.srt        the same captions as an .srt subtitle file
  fetched/VIDEO_ID/captions.txt        caption text, one cue per line
  fetched/VIDEO_ID/pinned_comment.txt  if a pinned comment exists
  fetched/VIDEO_ID/page.txt            text of the linked transcript page, if found
  fetched/VIDEO_ID/info.json           video length, caption kind, page url
  fetched/compare.csv                  one row per video: words in each source, similarity to
                                       the current transcript (0-1), best source, errors

Similarity = how much of the word sequence two texts share (1.0 = same words in the same order).
A low score for the current transcript against all candidates means it probably does not
belong to this video (version).

If YouTube refuses ("sign in to confirm you're not a bot"), export your browser's YouTube
cookies to a file and add --cookies cookies.txt. Keep yt-dlp up to date
(python -m pip install -U yt-dlp): YouTube changes often and old versions stop working.
"""
import argparse
import csv
import difflib
import html
import json
import os
import re
import sys
import time
import urllib.request
from html.parser import HTMLParser

PAGE_HOSTS = ("dailymoth.com",)                 # description links that hold transcripts
UA = "Mozilla/5.0 (X11; Linux x86_64) research-transcript-fetch"


# ------------------------------------------------------------------ parsing helpers
def parse_vtt(text):
    """WebVTT -> [{start, end, text}]. Removes tags and the repeated lines of rolling auto-captions."""
    def secs(t):
        p = t.replace(",", ".").split(":")
        return round(sum(float(x) * 60 ** i for i, x in enumerate(reversed(p))), 3)
    cues, last = [], ""
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [l for l in block.split("\n") if l.strip()]
        tline = next((l for l in lines if "-->" in l), None)
        if not tline:
            continue
        a, b = [x.strip().split(" ")[0] for x in tline.split("-->")]
        body = [re.sub(r"<[^>]+>", "", l).strip() for l in lines[lines.index(tline) + 1:]]
        body = [html.unescape(l) for l in body if l]
        new = [l for l in body if l != last and l not in (c["text"] for c in cues[-3:])]
        if new:
            cues.append(dict(start=secs(a), end=secs(b), text=" ".join(new)))
            last = body[-1]
    return cues


class _Text(HTMLParser):
    """Collect visible paragraph text, preferring the main article body."""
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript"}

    def __init__(self):
        super().__init__()
        self.skip, self.in_p, self.buf, self.paras = 0, 0, [], []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in ("p", "li", "h2", "h3"):
            self.in_p += 1
        elif tag == "br" and self.in_p:
            self.buf.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in ("p", "li", "h2", "h3") and self.in_p:
            self.in_p -= 1
            t = re.sub(r"[ \t]+", " ", "".join(self.buf)).strip()
            if t:
                self.paras.append(t)
            self.buf = []

    def handle_data(self, data):
        if self.in_p and not self.skip:
            self.buf.append(data)


def to_srt(cues):
    """[{start, end, text}] -> SRT text (1, 00:00:01,000 --> 00:00:03,500, text, blank line)."""
    def ts(t):
        ms = int(round(float(t) * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        sec, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"
    return "".join(f"{i}\n{ts(c['start'])} --> {ts(c['end'])}\n{c['text']}\n\n"
                   for i, c in enumerate(cues, 1))


def page_text(raw_html):
    p = _Text()
    p.feed(raw_html)
    return "\n".join(p.paras)


def words(text):
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def similarity(a, b):
    """Share of the word sequence two texts have in common (0-1), symmetric."""
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 0.0
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    return round(2 * sum(m.size for m in sm.get_matching_blocks()) / (len(wa) + len(wb)), 3)


def current_text(path):
    if not path or not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as f:
        return "\n".join(t.get("text") or "" for t in json.load(f)["turns"])


def page_links(description):
    """Transcript-page links in a description, the ones on a "Transcript:" line first.
    Links may be written without https:// (e.g. "Transcript: www.dailymoth.com/blog/...")."""
    labeled, other = [], []
    for line in (description or "").splitlines():
        for m in re.finditer(r"(?:https?://|www\.)[^\s)>\]\"']+", line):
            u = m.group(0).rstrip(".,")
            if not any(h in u for h in PAGE_HOSTS):
                continue
            u = u if u.startswith("http") else "https://" + u
            (labeled if "transcript" in line[:m.start()].lower() else other).append(u)
    out = []
    for u in labeled + other:
        if u not in out:
            out.append(u)
    return out


def transcript_links(description):
    """The subset of page_links that sit on a "Transcript:" line."""
    return [u for u in page_links(description)
            if any("transcript" in l[:l.find(u.split("://")[1])].lower()
                   for l in (description or "").splitlines() if u.split("://")[1] in l)]


# ------------------------------------------------------------------ fetching
def fetch_url(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def fetch_youtube(vid, cookies=None, max_comments=30):
    """Video info (description, length, captions, comments) via yt-dlp, without the video."""
    from yt_dlp import YoutubeDL
    # ignore_no_formats_error: we never download the video, so a missing video format must not
    # stop us from reading the description, captions and comments.
    opts = dict(skip_download=True, quiet=True, no_warnings=True, getcomments=True,
                ignore_no_formats_error=True, check_formats=False,
                extractor_args={"youtube": {"max_comments": [str(max_comments)],
                                            "comment_sort": ["top"]}})
    if cookies:
        opts["cookiefile"] = cookies
    with YoutubeDL(opts) as ydl:
        return ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)


def pick_captions(info):
    """(kind, vtt url) for English: uploaded captions first, else automatic ones."""
    for kind, key in (("uploaded", "subtitles"), ("automatic", "automatic_captions")):
        tracks = info.get(key) or {}
        for lang in sorted(tracks, key=lambda l: (l not in ("en", "en-US"), l)):
            if lang == "en" or lang.startswith("en-") or lang.startswith("en_"):
                for f in tracks[lang]:
                    if f.get("ext") == "vtt":
                        return kind, f["url"]
    return None, None


def process(vid, out_dir, current_dir, cookies=None, yt=None, get=None):
    yt, get = yt or fetch_youtube, get or fetch_url
    d = os.path.join(out_dir, vid)
    os.makedirs(d, exist_ok=True)
    row = dict(video=vid, length_s="", caption_kind="", caption_words=0, pinned_words=0,
               page_words=0, current_words=0, sim_captions="", sim_pinned="", sim_page="",
               best_source="", page_url="", page_from="", error="")
    cur = current_text(os.path.join(current_dir, f"{vid}.transcript.json")) if current_dir else ""
    row["current_words"] = len(words(cur))
    try:
        info = yt(vid, cookies)
    except Exception as e:                      # keep going with the other videos
        row["error"] = f"youtube: {str(e)[:150]}"
        return row
    row["length_s"] = info.get("duration") or ""
    desc = info.get("description") or ""
    with open(os.path.join(d, "description.txt"), "w", encoding="utf-8") as f:
        f.write(desc)
    texts = {}
    kind, url = pick_captions(info)
    if url:
        try:
            cues = parse_vtt(get(url))
            row["caption_kind"] = kind
            with open(os.path.join(d, "captions.json"), "w", encoding="utf-8") as f:
                json.dump(cues, f, ensure_ascii=False, indent=1)
            with open(os.path.join(d, "captions.srt"), "w", encoding="utf-8") as f:
                f.write(to_srt(cues))
            texts["captions"] = "\n".join(c["text"] for c in cues)
            with open(os.path.join(d, "captions.txt"), "w", encoding="utf-8") as f:
                f.write(texts["captions"])
        except Exception as e:
            row["error"] += f" captions: {str(e)[:100]}"
    pinned = [c for c in (info.get("comments") or []) if c.get("is_pinned")]
    if pinned:
        texts["pinned"] = pinned[0].get("text") or ""
        with open(os.path.join(d, "pinned_comment.txt"), "w", encoding="utf-8") as f:
            f.write(texts["pinned"])
    labeled = transcript_links(desc)
    for link in page_links(desc)[:3]:
        try:
            t = page_text(get(link))
        except Exception as e:
            row["error"] += f" page: {str(e)[:100]}"
            continue
        if link in labeled and words(t):        # the "Transcript:" link wins outright
            texts["page"], row["page_url"], row["page_from"] = t, link, "transcript link"
            break
        if len(words(t)) > len(words(texts.get("page", ""))):
            texts["page"], row["page_url"], row["page_from"] = t, link, "other link"
    if "page" in texts:
        with open(os.path.join(d, "page.txt"), "w", encoding="utf-8") as f:
            f.write(texts["page"])
    for k in ("captions", "pinned", "page"):
        row[{"captions": "caption_words"}.get(k, f"{k}_words")] = len(words(texts.get(k, "")))
        if k in texts and cur:
            row[f"sim_{k}"] = similarity(cur, texts[k])
    sims = {k: row[f"sim_{k}"] for k in ("captions", "pinned", "page") if row[f"sim_{k}"] != ""}
    if sims:
        row["best_source"] = max(sims, key=sims.get)
    with open(os.path.join(d, "info.json"), "w", encoding="utf-8") as f:
        json.dump({k: row[k] for k in ("video", "length_s", "caption_kind", "page_url")}, f, indent=1)
    row["error"] = row["error"].strip()
    return row


FIELDS = ["video", "length_s", "current_words", "caption_kind", "caption_words", "pinned_words",
          "page_words", "sim_captions", "sim_pinned", "sim_page", "best_source", "page_url", "page_from", "error"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[])
    ap.add_argument("--videos_file")
    ap.add_argument("--current_dir", help="folder with the current VIDEO_ID.transcript.json files")
    ap.add_argument("--out_dir", default="fetched")
    ap.add_argument("--cookies", help="cookies.txt exported from a browser, if YouTube refuses")
    ap.add_argument("--pause", type=float, default=3.0, help="seconds to wait between videos")
    a = ap.parse_args()
    vids = list(a.videos)
    if a.videos_file:
        with open(a.videos_file, encoding="utf-8") as f:
            vids += [l.strip() for l in f if l.strip() and not l.startswith("#")]
    vids = list(dict.fromkeys(vids))
    if not vids:
        sys.exit("give --videos or --videos_file")
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for i, v in enumerate(vids, 1):
        r = process(v, a.out_dir, a.current_dir, a.cookies)
        rows.append(r)
        print(f"[{i}/{len(vids)}] {v}: captions {r['caption_kind'] or '-'} ({r['caption_words']} w), "
              f"pinned {r['pinned_words']} w, page {r['page_words']} w; similarity to current: "
              f"captions {r['sim_captions'] or '-'}, pinned {r['sim_pinned'] or '-'}, page {r['sim_page'] or '-'}"
              + (f"  ERROR {r['error']}" if r["error"] else ""))
        if i < len(vids):
            time.sleep(a.pause)
    with open(os.path.join(a.out_dir, "compare.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"Wrote {os.path.join(a.out_dir, 'compare.csv')}")


if __name__ == "__main__":
    main()
