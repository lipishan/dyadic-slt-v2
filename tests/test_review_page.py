"""Tests for data/review_page.py: which cards are made, and the page around them."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
import review_page as rp  # noqa: E402


def U(v, lines, who, s, e, conf="plausible", kind="single_source", **kw):
    d = dict(video=v, lines=str(lines), signer=who, start=str(s), end=str(e), confidence=conf,
             plausible_kind=kind if conf == "plausible" else "", text=f"text {lines}", words="8",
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

def test_cards():
    cards = rp.make_cards(TURNS, NAMES)
    by = {c["id"]: c for c in cards}
    assert by["A|V1|DAILY MOTH"]["kind"] == "label"
    assert not any(c["section"] == "B" for c in cards)          # annotation-first: no missing-line cards
    assert "C|V1|7" in by and "D|V1|8" in by
    assert by["D|V1|8"]["tool"].startswith("0:38.0–0:41.0")
    assert "E|V2|-" in by and "E|V1|-" not in by


def test_page_and_prefill():
    names = NAMES + [dict(person_id="V5:Woman", name="Woman", videos="V5", status="check", note="")]
    cards = rp.name_cards([U("lFYahVTltg0", 9, "Woman", 1, 4)],
                          [dict(person_id="lFYahVTltg0:Woman", name="Woman", videos="lFYahVTltg0")])
    assert cards[0]["prefill"] == "Shayna Unger"
    page = rp.build_page(rp.make_cards(TURNS, names) + cards, {}, [], ["Alex", "Ann"])
    assert page.startswith("<!DOCTYPE html>") and "Download answers" in page
    assert 'value="Shayna Unger"' in page and '<option value="Alex">' in page
    assert "watch?v=V1&amp;t=29s" in page or "watch?v=V1&t=29s" in page     # 2 s before line 7


def test_missing_gallery_is_explained():
    page = rp.build_page(rp.make_cards(TURNS, NAMES), {}, [], ["Alex"])
    assert "No pictures on this page" in page


def test_time_formats():
    assert rp.mmss(62.5) == "1:02.5" and rp.mmss(5) == "0:05.0" and rp.mmss(3725) == "1:02:05.0"
    assert rp.parse_time("1:02.5") == 62.5 and rp.parse_time("1:02:05") == 3725.0
    assert rp.parse_time("62") == 62.0 and rp.parse_time("1,5") == 1.5
    assert rp.parse_time("abc") is None and rp.parse_time("1:2:3:4") is None and rp.parse_time("") is None


def test_new_labels_tool_only_and_spot_checks():
    turns = TURNS + [
        U("V1", "tool 12", "Alex", 50, 52, kind="tool_only"),
        U("1HLIHVfPiWE", 1, "Interviewer", 0, 7), U("1HLIHVfPiWE", 2, "NTID President", 7, 8),
        U("1HLIHVfPiWE", 3, "Interviewer", 8, 12), U("1HLIHVfPiWE", 4, "NTID President", 12, 70),
        U("V3", 1, "Host", 0, 5, kind="disputed", a2_signer="Renca")]
    cards = rp.make_cards(turns, NAMES, spot_videos=["1HLIHVfPiWE"])
    by = {c["id"]: c for c in cards}
    assert by["A|1HLIHVfPiWE|NTID President"].get("prefill", "") == ""      # no suggestions
    assert by["A|1HLIHVfPiWE|NTID President"]["lines"] == "4"           # longest unit shown
    assert by["A|V3|Host"].get("prefill", "") == ""
    assert "A|V1|Alex" not in by and "A|V1|Ann" not in by               # known names: no card
    assert "F|V1|tool 12" in by
    assert [c["lines"] for c in cards if c["section"] == "G"] == ["1", "3", "4"]
    page = rp.build_page(cards, {}, [], ["Alex"])
    assert page.index('id="F"') < page.index('id="G"') < page.index('id="D"')


def test_answered_names_are_not_asked_again():
    turns = [U("1HLIHVfPiWE", 1, "Caroline Solomon", 0, 7), U("V1", 2, "DAILY MOTH", 6, 9)]
    cards = rp.make_cards(turns, NAMES, answered={("1HLIHVfPiWE", "Caroline Solomon"), ("V1", "DAILY MOTH")})
    assert not [c for c in cards if c["section"] == "A"]


def test_name_pair_cards():
    turns = [dict(U("V9", i, "Alex", i * 10, i * 10 + 4, kind="disputed", a2_signer="Alex"),
                  tool_signer="Interviewer") for i in (1, 2, 3)]
    turns += [dict(U("V9", 4, "Bo", 50, 55, kind="disputed", a2_signer="Bo"), tool_signer="Bo")]
    turns += [dict(U("V9", 47, "Renca", 60, 65, a2_signer="Renca"), tool_signer="Amaree",
                   reasons="signer fixed in review")]
    cards = [c for c in rp.make_cards(turns, NAMES) if c["section"] == "N"]
    assert [c["id"] for c in cards] == ["N|V9|Interviewer|Alex"]
    assert cards[0]["units"] == 3 and not cards[0].get("prefill")
    page = rp.build_page(cards, {}, [], ["Alex"])
    assert 'id="N"' in page and 'data-k="person"' in page


def test_prefilled_name_alone_does_not_count_as_answered():
    page = rp.build_page([], {}, [], [])
    assert "function isDone(a){return !!(a.answer||a.start||a.end)}" in page


def test_partial_confirmation_cards_are_five_fixed_random_lines():
    turns = [U("P", f"tool {i}", "Bo", i * 10, i * 10 + 5,
               reasons="annotator2 skipped this line; he covers only 20% of the tool's signing time")
             for i in range(1, 21)]
    a = [c["id"] for c in rp.make_cards(turns, NAMES) if c["section"] == "G"]
    b = [c["id"] for c in rp.make_cards(turns, NAMES) if c["section"] == "G"]
    assert len(a) == 5 and a == b                                    # same 5 every time the page is built
    assert not [c for c in rp.make_cards(turns, NAMES) if c["section"] == "F"]


def test_answered_c_cards_are_hidden():
    cards = [dict(id="C|V|3", section="C", video="V", lines="3"),
             dict(id="C|V|tool 9", section="C", video="V", lines="tool 9"),
             dict(id="C|OaSmZgZIbeI|tool 9", section="C", video="OaSmZgZIbeI", lines="tool 9"),
             dict(id="C|V|5", section="C", video="V", lines="5"),
             dict(id="F|V|tool 2", section="F", video="V", lines="tool 2"),
             dict(id="D|V|7", section="D", video="V", lines="7")]
    done = {"C|V|3", "C|OaSmZgZIbeI|9", "C|V|9", "D|V|7"}
    kept, hidden = rp.hide_answered(cards, done)
    assert [c["id"] for c in kept] == ["C|V|tool 9", "C|V|5", "F|V|tool 2"] and hidden == 3


def test_repo_answers_are_found():
    done = rp.answered_ids()
    assert "C|MzoVgNGuDrs|6" in done and "D|nvPmnV2vryA|36" in done and "N|OaSmZgZIbeI|Alex|DAILY MOTH" in done


def test_short_and_memory_only_disputed_units_get_no_card():
    turns = [dict(U("V", 1, "Alex", 0, 2, kind="disputed", a2_signer="Alex"), words="2"),
             dict(U("V", 2, "Alex", 3, 9, kind="disputed", a2_signer="Alex"), words="12"),
             dict(U("M", 3, "Bo", 0, 9, kind="disputed", a2_signer="Bo"), words="12", memory_only="yes")]
    ids = [c["id"] for c in rp.make_cards(turns, NAMES) if c["section"] == "D"]
    assert ids == ["D|V|2"]
