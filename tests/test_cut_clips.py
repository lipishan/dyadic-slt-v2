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
