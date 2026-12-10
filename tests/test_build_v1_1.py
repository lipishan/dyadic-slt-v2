import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import build_v1_1 as b  # noqa: E402


def test_names_follow_annotator_2():
    a2 = {"Alex", "Mirus", "Congressman Joe Morelle"}
    assert b.fix_name("Dr. IV Mirus", a2)[:2] == ("Mirus", None)
    assert b.fix_name("Convo interpreter (for Joe Morelle)", a2)[:2] == ("Congressman Joe Morelle", "interpreter_for")
    assert b.fix_name("Alex", a2) == ("Alex", None, "")
    assert b.fix_name("Renca", a2)[0] == "Renca"                                # no match: left as is


def unit(video, lines, source="annotator2", conf="confirmed", kind="", signer="Alex", start="1"):
    return dict(video=video, lines=lines, source=source, confidence=conf, plausible_kind=kind, signer=signer,
                signer_role="", start=start, end=str(float(start) + 2), text="x", words="1", memory_only="",
                tool_start="", tool_end="", tool_signer="")


def test_build_keeps_other_videos_and_applies_the_rules():
    v1 = [dict(unit("OLD", "1"), split="test", review="", target="yes", target_reason=""),
          dict(unit("NEW", "1"), split="train", review="", target="yes", target_reason="")]
    new = [unit("NEW", "1"), unit("NEW", "2", "annotator2", "plausible", "disputed", start="3"),
           unit("NEW", "tool 3", "tool", "plausible", "tool_only", "Dr. Alex", start="5"),
           unit("NEW", "tool 4", "tool", "suspicious", start="7"), unit("OLD", "9", start="9")]
    out, log, _ = b.build(v1, new, ["NEW"], {}, {}, {"NEW": "train", "OLD": "test"})
    got = {(u["video"], u["lines"]): u for u in out}
    assert ("OLD", "9") not in got and got[("OLD", "1")]["split"] == "test"       # other videos: v1 rows
    assert got[("NEW", "2")]["review"] == "auto:annotator2" and got[("NEW", "2")]["target"] == "yes"
    t = got[("NEW", "tool 3")]
    assert t["target"] == "yes" and t["review"] == "auto:tool_only_kept" and t["signer"] == "Alex"
    s = got[("NEW", "tool 4")]
    assert s["target"] == "no" and s["review"] == "auto:memory_only"
    assert [u["lines"] for u in out] == ["1", "1", "2", "tool 3", "tool 4"]


def test_dropped_video_is_left_out():
    v1 = [dict(unit("OLD", "1"), split="test", review="", target="yes", target_reason=""),
          dict(unit("BAD", "1"), split="train", review="", target="yes", target_reason="")]
    new = [unit("BAD", "1"), unit("BAD", "tool 2", "tool", start="3")]
    out, _, _ = b.build(v1, new, ["BAD"], {}, {}, {"BAD": "train"}, {"BAD": "cannot see signing"})
    assert [u["video"] for u in out] == ["OLD"]
    assert "MzoVgNGuDrs" in b.read_drop()
