"""Tests for data/review_page.py: which cards are made, and the page around them."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
import review_page as rp  # noqa: E402


def U(v, lines, who, s, e, conf="plausible", kind="single_source", **kw):
    d = dict(video=v, lines=str(lines), signer=who, start=str(s), end=str(e), confidence=conf,
             plausible_kind=kind if conf == "plausible" else "", text=f"text {lines}", words="5",
             wps="1.0", reasons="", a2_start="", a2_end="", a2_signer="", tool_start="", tool_end="",
             tool_signer="")
    d.update(kw)
    return d


TURNS = [U("V1", 1, "Alex", 0, 5), U("V1", 2, "DAILY MOTH", 6, 9), U("V1", "5-6", "Ann", 20, 30),
         U("V1", 7, "Ann", 31, 31.5, conf="suspicious", reasons="fails: speed_implausible"),
         U("V1", 8, "Alex", 40, 45, kind="disputed", a2_start="40", a2_end="45", a2_signer="Alex",
           tool_start="38", tool_end="41", tool_signer="Alex"),
         U("V2", 1, "Solo", 0, 10)]
NAMES = [dict(person_id="Alex", name="Alex", videos="V1 V3", status="auto", note=""),
         dict(person_id="V1:DAILY MOTH", name="DAILY MOTH", videos="V1", status="check", note="label"),
         dict(person_id="Ann", name="Ann", videos="V1", status="auto", note=""),
         dict(person_id="Solo", name="Solo", videos="V2", status="auto", note="")]
INV = [dict(video="V1", signed_lines_nobody_annotated="3 4"), dict(video="V2", signed_lines_nobody_annotated=""),
       dict(video="V9", signed_lines_nobody_annotated="all")]


def test_cards(tmp_path):
    (tmp_path / "V1.transcript.json").write_text(json.dumps({"turns": [
        {"speaker": "Alex", "text": "a"}, {"speaker": None, "text": "b"}, {"speaker": "Ann", "text": "Three"},
        {"speaker": "Ann", "text": "Four"}]}), encoding="utf-8")
    cards = rp.make_cards(TURNS, INV, NAMES, str(tmp_path))
    by = {c["id"]: c for c in cards}
    assert by["A|V1|DAILY MOTH"]["kind"] == "label"
    b = by["B|V1|3-4"]                                   # lines 3+4 in one block
    assert (b["start"], b["end"]) == (9.0, 20.0)         # between line 2's end and line 5's start
    assert [r["text"] for r in b["rows"]] == ["Three", "Four"]
    assert "B|V9|all" in by
    assert "C|V1|7" in by and "D|V1|8" in by
    assert by["D|V1|8"]["tool"].startswith("0:38.0–0:41.0")
    assert "E|V2|-" in by and "E|V1|-" not in by


def test_page_and_prefill():
    names = NAMES + [dict(person_id="V5:Woman", name="Woman", videos="V5", status="check", note="")]
    cards = rp.name_cards([U("lFYahVTltg0", 9, "Woman", 1, 4)],
                          [dict(person_id="lFYahVTltg0:Woman", name="Woman", videos="lFYahVTltg0")])
    assert cards[0]["prefill"] == "Shayna Unger"
    page = rp.build_page(rp.make_cards(TURNS, INV, names, None) + cards, {}, [], ["Alex", "Ann"])
    assert page.startswith("<!DOCTYPE html>") and "Download answers" in page
    assert 'value="Shayna Unger"' in page and '<option value="Alex">' in page
    assert "watch?v=V1&amp;t=29s" in page or "watch?v=V1&t=29s" in page     # 2 s before line 7


def test_missing_gallery_is_explained():
    page = rp.build_page(rp.make_cards(TURNS, INV, NAMES, None), {}, [], ["Alex"])
    assert "No pictures on this page" in page


def test_time_formats():
    assert rp.mmss(62.5) == "1:02.5" and rp.mmss(5) == "0:05.0" and rp.mmss(3725) == "1:02:05.0"
    assert rp.parse_time("1:02.5") == 62.5 and rp.parse_time("1:02:05") == 3725.0
    assert rp.parse_time("62") == 62.0 and rp.parse_time("1,5") == 1.5
    assert rp.parse_time("abc") is None and rp.parse_time("1:2:3:4") is None and rp.parse_time("") is None
