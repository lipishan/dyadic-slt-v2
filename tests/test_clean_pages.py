import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import clean_pages as cp  # noqa: E402

PAGE = [
    "DEAF NEWS",
    "Callie Frye, Daily Moth Reporter:",
    "[Video description: two people signing]",
    "Callie: Hello! I am fond of learning various cultures.",
    "Yes.",
    "Next question.",
    "Manae Makino: Thank you for having me.",
    "(Shows a JSL sign)",
    "Callie: I hope you enjoyed watching!",
    "Alex Abenchuchan",
    "February 1, 2022",
    "Share",
    "0 Likes",
    "Previous Deaf humor: ASR captions",
    "business@dailymoth.com",
    "Hours",
]


def test_keeps_transcript_and_drops_site_text():
    kept, removed = cp.clean(PAGE)
    assert kept == PAGE[1:9]                       # byline, notes and the mid "Yes." are kept
    why = {p: r for _, p, r in removed}
    assert why["DEAF NEWS"] == "short line at start"
    assert why["Alex Abenchuchan"] == "short line at end"
    assert why["February 1, 2022"] == "date"
    assert why["business@dailymoth.com"] == "link or e-mail"
    assert why["Previous Deaf humor: ASR captions"] == "website text"


def test_long_sentence_starting_with_a_site_word_is_kept():
    s = ("Follow the signs of the airport staff, I was told, but nobody there could sign "
         "and nobody wrote anything down for me at all.")
    kept, _ = cp.clean(["Alex: Hi.", s, "Alex: Bye."])
    assert s in kept


def test_writes_files_next_to_page(tmp_path):
    d = tmp_path / "VID"
    d.mkdir()
    (d / "page.txt").write_text("\n".join(PAGE), encoding="utf-8")
    assert cp.clean_video(str(d)) == (16, 8, 8)
    assert (d / "page_clean.txt").read_text(encoding="utf-8").splitlines() == PAGE[1:9]
    assert "(date) February 1, 2022" in (d / "page_removed.txt").read_text(encoding="utf-8")
    assert cp.clean_video(str(tmp_path / "none")) is None
