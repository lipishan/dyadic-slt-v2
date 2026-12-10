import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import cut_clips as cc  # noqa: E402
from test_choose_signer import person  # noqa: E402

T = [i / 10 for i in range(0, 101)]
ROW = dict(video="V", lines="40", signer="Caroline", start="2", end="4", track_id="2",
           x1="400", y1="0", x2="515", y2="230", flags="unclear_signer")


def test_answers_wrong_person_not_visible_unsure():
    tracks = {1: person(1, 0.0, False, T), 2: person(2, 400.0, False, T)}
    r, st = cc.apply_answer(dict(ROW), "wrong_person", tracks)
    assert st == "ok_other_person" and r["track_id"] == 1 and r["x1"] == 0.0
    assert cc.apply_answer(dict(ROW), "not_visible", tracks)[1] == "no_clip_signer_not_visible"
    assert cc.apply_answer(dict(ROW), "unsure", tracks)[1] == "check_unsure"
    assert cc.apply_answer(dict(ROW), "", tracks)[1] == "ok"
    alone = {2: person(2, 400.0, False, T)}
    assert cc.apply_answer(dict(ROW), "wrong_person", alone)[1] == "no_clip_wrong_person_no_other"


def test_snap_moves_boundaries_to_hand_movement():
    still = person(1, 0.0, False, T[:30])                     # 0-2.9 s hands at rest
    moving = person(1, 0.0, True, T[30:])                     # signing starts at 3.0 s
    s, e, snapped = cc.snap(still + moving, 2.5, 8.0)         # annotation starts 0.5 s too early
    assert snapped and 2.9 <= s <= 3.1 and e >= 8.0


def test_snap_keeps_times_without_movement():
    assert cc.snap(person(1, 0.0, False, T), 2.0, 4.0) == (2.0, 4.0, False)


def test_cut_command_and_name():
    cmd = cc.cut_cmd("ffmpeg", "v.mp4", 1.5, 4.25, ("10.5", "0", "300.9", "400.2"), "o.mp4")
    assert cmd[cmd.index("-ss") + 1] == "1.500" and cmd[cmd.index("-to") + 1] == "4.250"
    assert "crop=w='trunc(min(290,iw-10)/2)*2':h='trunc(min(400,ih-0)/2)*2':x=10:y=0" in cmd
    assert "-an" in cmd and "veryfast" in cmd
    assert cc.clip_name("V", "tool 5-22") == "V__tool_5-22.mp4"


def test_snap_does_not_pull_into_a_previous_sentence():
    """The signer moves straight through the start (previous sentence of the same turn): start is kept."""
    s, e, _ = cc.snap(person(1, 0.0, True, T), 3.0, 6.0)
    assert s == 3.0


def test_drawn_box_is_used_with_padding(tmp_path):
    d = tmp_path / "cc"
    d.mkdir()
    (d / "a.csv").write_text('video,lines,answer,note,x1,y1,x2,y2\n"V","40","drawn","","10","20","110","220"\n'
                             '"V","41","ok","","","","",""\n', encoding="utf-8")
    ans = cc.read_answers(str(d))
    assert ans[("V", "40", "")] == ("drawn", (10.0, 20.0, 110.0, 220.0)) and ans[("V", "41", "")] == "ok"
    tracks = {1: person(1, 0.0, False, T), 2: person(2, 400.0, False, T)}
    r, st = cc.apply_answer(dict(ROW), ans[("V", "40", "")], tracks)
    assert st == "ok_drawn_box" and (r["x1"], r["y1"], r["x2"], r["y2"]) == (0.0, 0.0, 125.0, 250.0)
    assert r["track_id"] == 1                                       # the person under the drawn box


SHOTS = [dict(ROW, lines="13", start="1", end="9", shot=1, n_shots=2, shot_start=1.0, shot_end=4.95,
              track_id="1", x1="0", y1="0", x2="600", y2="400", flags=""),
         dict(ROW, lines="13", start="1", end="9", shot=2, n_shots=2, shot_start=4.95, shot_end=9.0,
              track_id="3", x1="320", y1="0", x2="620", y2="400", flags="unclear_signer")]


def test_answers_per_shot_and_old_answers():
    old = {("V", "13", ""): ("drawn", (0.0, 0.0, 100.0, 100.0))}            # drawn on the middle (5.0 s)
    assert cc.answer_for(SHOTS[0], old) == "" and cc.answer_for(SHOTS[1], old) == old[("V", "13", "")]
    assert cc.answer_for(SHOTS[0], {("V", "13", ""): "wrong_person"}) == ""   # old non-box answer: re-ask
    assert cc.answer_for(SHOTS[1], {("V", "13", "2"): "ok"}) == "ok"
    assert cc.answer_for(dict(ROW), {("V", "40", ""): "unsure"}) == "unsure"  # one-shot unit: old answer counts


def test_unit_with_two_shots_is_cut_in_two_parts():
    row, parts, s2, e2 = cc.plan_unit([dict(r) for r in SHOTS], {}, {})
    assert row["n_shots"] == 2 and row["status"] == "ok" and s2 == 0.7 and abs(e2 - 9.3) < 1e-9
    assert [(round(a, 2), round(b, 2)) for a, b, _ in parts] == [(0.7, 4.95), (4.95, 9.3)]
    cmd = cc.cut_shots_cmd("ffmpeg", "v.mp4", s2, e2, parts, "o.mp4")
    g = cmd[cmd.index("-filter_complex") + 1]
    assert "split=2" in g and "trim=start=0.000:end=4.250" in g and "concat=n=2" in g
    assert "scale=600:400:force_original_aspect_ratio=decrease,pad=600:400" in g


def test_shot_answered_not_visible_is_left_out():
    row, parts, _, _ = cc.plan_unit([dict(r) for r in SHOTS], {("V", "13", "1"): "not_visible"}, {})
    assert len(parts) == 1 and row["status"] == "ok_some_shots_left_out" and parts[0][0] == 4.95


def test_cut_key_changes_when_the_box_changes(tmp_path):
    _, parts, s2, e2 = cc.plan_unit([dict(r) for r in SHOTS], {}, {})
    k1 = cc.cut_key(s2, e2, parts)
    _, parts2, _, _ = cc.plan_unit([dict(r) for r in SHOTS], {("V", "13", "2"): ("drawn", (0.0, 0.0, 50.0, 50.0))}, {})
    assert k1 == cc.cut_key(s2, e2, parts) and k1 != cc.cut_key(s2, e2, parts2)
    p = tmp_path / "clips.csv"
    p.write_text("video,lines,cut_key\nV,13,abc\n", encoding="utf-8")
    assert cc.old_keys(str(p)) == {("V", "13"): "abc"} and cc.old_keys(str(tmp_path / "none.csv")) == {}


def test_one_unsure_shot_makes_the_unit_unsure():
    row, parts, _, _ = cc.plan_unit([dict(r) for r in SHOTS], {("V", "13", "2"): "unsure"}, {})
    assert row["status"] == "check_unsure" and len(parts) == 2               # clip still cut, for memory
