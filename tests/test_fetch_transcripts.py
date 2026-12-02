"""Tests for data/fetch_transcripts.py without internet (YouTube and the web page are faked)."""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
import fetch_transcripts as ft  # noqa: E402

VTT = """WEBVTT
Kind: captions

00:00:01.000 --> 00:00:03.500
<c>Here is an interview</c> with Liz.

00:00:03.500 --> 00:00:05.000
Here is an interview with Liz.
Josh and I have been together

00:01:05.000 --> 00:01:07.250
for over 20 years.
"""


def test_parse_vtt_drops_rolling_repeats_and_tags():
    cues = ft.parse_vtt(VTT)
    assert [c["text"] for c in cues] == ["Here is an interview with Liz.", "Josh and I have been together",
                                         "for over 20 years."]
    assert cues[2]["start"] == 65.0 and cues[2]["end"] == 67.25


def test_page_text_and_links_and_similarity():
    raw = ("<html><nav><p>Menu</p></nav><article><p>Alex: Hello &amp; welcome.</p>"
           "<p>Liz: Thank you.</p></article><script>x()</script></html>")
    assert ft.page_text(raw) == "Alex: Hello & welcome.\nLiz: Thank you."
    assert ft.page_links("Transcript: https://www.dailymoth.com/blog/abc. Shop https://x.com") == \
        ["https://www.dailymoth.com/blog/abc"]
    assert ft.similarity("a b c d", "a b c d") == 1.0
    assert ft.similarity("a b c d", "a b x y") == 0.5
    assert ft.similarity("", "a") == 0.0


def test_pick_captions_prefers_uploaded_english():
    info = {"subtitles": {"es": [{"ext": "vtt", "url": "es"}], "en-US": [{"ext": "vtt", "url": "up"}]},
            "automatic_captions": {"en": [{"ext": "vtt", "url": "auto"}]}}
    assert ft.pick_captions(info) == ("uploaded", "up")
    assert ft.pick_captions({"automatic_captions": {"en": [{"ext": "json3", "url": "j"},
                                                          {"ext": "vtt", "url": "a"}]}}) == ("automatic", "a")
    assert ft.pick_captions({}) == (None, None)


def test_process_with_fake_youtube(tmp_path):
    cur = tmp_path / "cur"
    cur.mkdir()
    (cur / "V.transcript.json").write_text(json.dumps({"turns": [
        {"text": "Here is an interview with Liz."}, {"text": "Josh and I have been together for over 20 years."}]}))
    info = {"duration": 120, "description": "Full transcript: https://www.dailymoth.com/blog/v",
            "subtitles": {"en": [{"ext": "vtt", "url": "CAP"}]},
            "comments": [{"text": "great"}, {"text": "Transcript: something else entirely", "is_pinned": True}]}
    pages = {"CAP": VTT, "https://www.dailymoth.com/blog/v":
             "<article><p>Here is an interview with Liz.</p><p>Josh and I have been together for over 20 years.</p></article>"}
    row = ft.process("V", str(tmp_path / "out"), str(cur), yt=lambda v, c: info, get=lambda u: pages[u])
    assert row["caption_kind"] == "uploaded" and row["sim_captions"] == 1.0
    assert row["caption_words"] > 0 and set(row) == set(ft.FIELDS)          # no stray columns
    assert row["sim_page"] == 1.0 and row["best_source"] in ("captions", "page")
    assert row["sim_pinned"] < 0.3
    assert row["length_s"] == 120 and row["error"] == ""
    assert (tmp_path / "out" / "V" / "captions.srt").read_text().startswith(
        "1\n00:00:01,000 --> 00:00:03,500\nHere is an interview with Liz.\n")
    for f in ("description.txt", "captions.json", "captions.srt", "captions.txt", "pinned_comment.txt", "page.txt", "info.json"):
        assert (tmp_path / "out" / "V" / f).exists(), f


def test_process_keeps_going_on_youtube_error(tmp_path):
    def boom(v, c):
        raise RuntimeError("Sign in to confirm you're not a bot")
    row = ft.process("V", str(tmp_path), None, yt=boom)
    assert row["error"].startswith("youtube: Sign in")


def test_youtube_options_do_not_need_a_video_format(monkeypatch):
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            seen["download"] = download
            return {}
    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    ft.fetch_youtube("V")
    assert seen["ignore_no_formats_error"] is True and seen["skip_download"] is True
    assert seen["download"] is False


def test_to_srt():
    assert ft.to_srt([dict(start=65, end=3725.25, text="Hi")]) == "1\n00:01:05,000 --> 01:02:05,250\nHi\n\n"


def test_main_writes_compare_csv(tmp_path, monkeypatch):
    info = {"duration": 60, "description": "", "subtitles": {"en": [{"ext": "vtt", "url": "CAP"}]}}
    monkeypatch.setattr(ft, "fetch_youtube", lambda v, c=None: info)
    monkeypatch.setattr(ft, "fetch_url", lambda u: VTT)
    monkeypatch.setattr(ft.time, "sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["x", "--videos", "A", "B", "--out_dir", str(tmp_path)])
    ft.main()
    rows = list(csv.DictReader(open(tmp_path / "compare.csv", encoding="utf-8")))
    assert [r["video"] for r in rows] == ["A", "B"]
    assert rows[0]["caption_words"] == "16" and rows[0]["caption_kind"] == "uploaded"


DESC = ("Alex interviews Dre Hollingsworth.\n\n"
        "Previous Coverage: https://www.dailymoth.com/blog/police-officers-handcuff\n\n"
        "Transcript: www.dailymoth.com/blog/interview-with-andrea-dre-hollingsworth\n")


def test_transcript_link_without_https_comes_first():
    assert ft.page_links(DESC) == ["https://www.dailymoth.com/blog/interview-with-andrea-dre-hollingsworth",
                                   "https://www.dailymoth.com/blog/police-officers-handcuff"]
    assert ft.transcript_links(DESC) == ["https://www.dailymoth.com/blog/interview-with-andrea-dre-hollingsworth"]


def test_transcript_link_wins_over_longer_page(tmp_path):
    info = {"duration": 60, "description": DESC}
    pages = {"https://www.dailymoth.com/blog/interview-with-andrea-dre-hollingsworth": "<p>Short interview.</p>",
             "https://www.dailymoth.com/blog/police-officers-handcuff": "<p>" + "long story " * 50 + "</p>"}
    row = ft.process("V", str(tmp_path), None, yt=lambda v, c=None: info, get=pages.__getitem__)
    assert row["page_from"] == "transcript link" and "interview" in row["page_url"]
    assert (tmp_path / "V" / "page.txt").read_text(encoding="utf-8") == "Short interview."
