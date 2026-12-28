import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import build_lists as bl  # noqa: E402


def U(lines, turn, signer, s, e, target="yes", video="V", split="test"):
    return dict(video=video, lines=lines, turn_id=turn, signer=signer, start=str(s), end=str(e),
                target=target, split=split, text=f"t{lines}", confidence="confirmed")


ROWS = [U("1", "1", "Alex", 0, 4), U("2", "2", "Bo", 4.5, 9), U("3", "2", "Bo", 9.2, 12),
        U("4", "3", "Alex", 11.5, 12.3, target="no"),            # back-channel overlapping Bo's turn
        U("5", "4", "Alex", 13, 15), U("6", "5", "Bo", 15.5, 20)]


def test_causality_overlap_and_labels():
    ex = {e["lines"]: e for e in bl.build(ROWS)["test"]}
    assert "4" not in ex                                            # not a target
    assert [h["turn_id"] for h in ex["1"]["history"]] == []
    # unit 3 is in turn 2 (started 4.5): Bo's own unit 2 of the same turn (dist 0), then turn 1 (ended 4.0)
    three = ex["3"]["history"]
    assert [(h["turn_id"], h["dist"], h["same_turn"], h["units"]) for h in three] == [
        ("2", 0, True, ["V__2"]), ("1", 1, False, ["V__1"])]
    assert [h["turn_id"] for h in ex["2"]["history"]] == ["1"]      # first unit of its turn: no same-turn entry
    six = ex["6"]["history"]
    assert [h["turn_id"] for h in six] == ["4", "3", "2", "1"]     # nearest first
    assert [h["rel"] for h in six] == ["partner", "partner", "self", "partner"]
    assert [h["dist"] for h in six] == [1, 2, 3, 4]
    assert six[2]["units"] == ["V__2", "V__3"]


def test_no_memory_turn_ends_after_the_current_turn_starts():
    for split in bl.build(ROWS).values():
        for e in split:
            cur_start = min(float(r["start"]) for r in ROWS if r["turn_id"] == e["turn_id"])
            assert all(h["end"] <= cur_start for h in e["history"] if not h["same_turn"])
            assert all(h["end"] <= e["start"] and h["rel"] == "self" for h in e["history"] if h["same_turn"])


def test_turn_that_ends_exactly_when_the_current_one_starts_is_in_memory():
    """2026-12-28: turns placed end to end (tool annotations) lost the partner's previous turn (end < start)."""
    rows = [U("1", "1", "Alex", 0, 468.583), U("2", "2", "Bo", 468.583, 475), U("3", "2", "Bo", 475, 480)]
    ex = {e["lines"]: e for e in bl.build(rows)["test"]}
    assert [(h["turn_id"], h["rel"], h["dist"]) for h in ex["2"]["history"]] == [("1", "partner", 1)]
    assert [(h["turn_id"], h["rel"], h["dist"]) for h in ex["3"]["history"]] == [("2", "self", 0), ("1", "partner", 1)]
    rows[0]["end"] = "468.584"                                       # still signing when Bo starts: stays out
    ex = {e["lines"]: e for e in bl.build(rows)["test"]}
    assert ex["2"]["history"] == []


def test_every_finished_turn_is_in_memory():
    """The other direction of the causality test, on the real dataset: no turn that had ended is missing."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), "..", "dataset", "dyadasl_v1.1.csv"),
                                    encoding="utf-8")))
    span = {}
    for r in rows:
        a, b = span.get((r["video"], r["turn_id"]), (1e9, -1.0))
        span[(r["video"], r["turn_id"])] = (min(a, float(r["start"])), max(b, float(r["end"])))
    by_video = {}
    for (v, t), se in span.items():
        by_video.setdefault(v, []).append((t, *se))
    for split in bl.build(rows).values():
        for e in split:
            start = span[(e["video"], e["turn_id"])][0]
            want = {t for t, _, end in by_video[e["video"]] if t != e["turn_id"] and end <= start}
            assert {h["turn_id"] for h in e["history"] if not h["same_turn"]} == want


def test_partner_back_channel_inside_the_turn_is_not_same_turn_memory():
    rows = [U("1", "1", "Alex", 0, 5), U("2", "1", "Bo", 5, 5.5, target="no"), U("3", "1", "Alex", 6, 9)]
    three = {e["lines"]: e for e in bl.build(rows)["test"]}["3"]["history"]
    assert [(h["dist"], h["units"]) for h in three] == [(0, ["V__1"])]


def test_repo_dataset_builds():
    import csv
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), "..", "dataset", "dyadasl_v1.csv"),
                                    encoding="utf-8")))
    out = bl.build(rows)
    assert {k: len(v) for k, v in out.items()} == {"train": 2267, "valid": 319, "test": 740}
    turn_start = {}
    for r in rows:
        k = (r["video"], r["turn_id"])
        turn_start[k] = min(turn_start.get(k, 1e9), float(r["start"]))
    for split in out.values():
        for e in split:
            assert all(h["end"] <= turn_start[(e["video"], e["turn_id"])] for h in e["history"] if not h["same_turn"])
            assert all(h["end"] <= e["start"] for h in e["history"] if h["same_turn"])


def test_clips_decide_targets_and_memory():
    import build_lists as bl
    rows = [dict(video="V", lines=str(i), split="test", target="yes", target_reason="") for i in range(4)]
    clips = {("V", "0"): "ok", ("V", "1"): "no_clip_signer_not_visible", ("V", "2"): "check_unsure"}
    out, n = bl.apply_clips(rows, clips)
    assert [(r["lines"], r["target"]) for r in out] == [("0", "yes")]
    assert n == {"no clip": 1, "no row in clips.csv": 1, "unsure crop -> left out": 1, "targets lost (test)": 3}


def test_listed_units_are_left_out():
    import build_lists as bl
    rows = [dict(video="V", lines=str(i), split="train", target="yes", target_reason="") for i in range(2)]
    out, n = bl.apply_clips(rows, {("V", "0"): "ok_some_shots_left_out", ("V", "1"): "ok"}, {("V", "0")})
    assert [(r["lines"], r["target"]) for r in out] == [("1", "yes")]
    assert n["hidden signing -> left out"] == 1
    assert ("Kg_IAycuXfs", "22") in bl.read_memory_only()


def test_units_table_lists_every_kept_unit(tmp_path):
    import csv as _csv
    from data.build_lists import write_units
    rows = [dict(video="V", lines="2", split="train", signer="A", turn_id="1", start="5", end="6", target="no", text="b"),
            dict(video="V", lines="1 3", split="train", signer="B", turn_id="0", start="1", end="2", target="yes", text="a")]
    write_units(rows, tmp_path / "u.csv")
    got = list(_csv.DictReader(open(tmp_path / "u.csv")))
    assert [(r["id"], r["target"], r["text"]) for r in got] == [("V__1_3", "yes", "a"), ("V__2", "no", "b")]
