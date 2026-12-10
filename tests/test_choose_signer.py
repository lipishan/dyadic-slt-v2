import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import choose_signer as cs  # noqa: E402
import track_people as tp  # noqa: E402


def person(tid, x, moving, times, h=200.0):
    """A person at x with wrists that move (signer) or stay still."""
    rows = []
    for i, t in enumerate(times):
        dx = (20.0 if i % 2 else -20.0) if moving else 0.0
        rows.append(dict(time=t, track_id=tid, x1=x, y1=0.0, x2=x + 100, y2=h, conf=0.9,
                         lw_x=x + 30 + dx, lw_y=120.0, lw_c=0.9, rw_x=x + 70 - dx, rw_y=120.0, rw_c=0.9))
    return rows


T = [i / 10 for i in range(0, 101)]      # 0..10 s at 10 per second


def test_moving_person_is_the_signer_and_box_is_padded():
    tracks = {1: person(1, 0.0, True, T), 2: person(2, 400.0, False, T)}
    tid, margin, cover, box, motion, n = cs.choose(tracks, 2.0, 5.0)
    assert tid == 1 and margin == 1.0 and cover == 1.0 and n == 2 and motion > 0
    assert box == (0.0, 0.0, 115.0, 230.0)          # padded by 15%, clipped at 0


def test_flags_unclear_lost_nobody_low_motion():
    both = {1: person(1, 0.0, True, T), 2: person(2, 400.0, True, T)}
    assert cs.choose(both, 0, 5)[1] < cs.MARGIN                     # both move: unclear
    flicker = [t for i, t in enumerate(T) if i % 8 < 3]                  # 1 seen 0.3 s of every 0.8 s
    gappy = {1: person(1, 0.0, True, flicker), 2: person(2, 400.0, False, T)}
    units = [dict(video="V", lines="1", signer="Alex", start="0", end="5"),     # 1 seen in 3/8 of the frames
             dict(video="V", lines="2", signer="Alex", start="6", end="9"),     # only 2 is there
             dict(video="V", lines="3", signer="Bo", start="20", end="25")]     # nobody
    plan = {r["lines"]: r for r in cs.plan_video(units, gappy)}
    assert "tracking_lost" in plan["1"]["flags"]
    assert plan["3"]["flags"] == "nobody"
    # camera cut: one person visible at a time, new track numbers -> no flag (person_changes is gone)
    tracks = {1: person(1, 0.0, True, T[:50]), 2: person(2, 400.0, True, T[50:])}
    units = [dict(video="V", lines=str(i), signer="Alex", start=str(s), end=str(s + 1.5))
             for i, s in enumerate((0.5, 2.0, 3.0, 6.0))]
    plan = {r["lines"]: r for r in cs.plan_video(units, tracks)}
    assert plan["3"]["track_id"] == 2 and all(r["flags"] == "" for r in plan.values())
    # a listener shot: only a still person visible -> low_motion
    still = {1: person(1, 0.0, True, T[:50]), 3: person(3, 0.0, False, T[50:])}
    plan = {r["lines"]: r for r in cs.plan_video(units, still)}
    assert plan["3"]["flags"] == "low_motion" and plan["0"]["flags"] == "" and plan["3"]["n_people"] == 1


def test_track_rows_from_a_result():
    class Arr(list):
        def __getitem__(self, i):
            return list.__getitem__(self, i) if not isinstance(i, tuple) else self[i[0]][i[1]]

    class B:
        xyxy = [[1, 2, 3, 4]]
        id = [7]
        conf = [0.9]

        def __len__(self):
            return 1

    class K:
        data = Arr([[[float(k), float(k) + 1, 0.8] for k in range(17)]])
        data.shape = (1, 17, 3)

    class R:
        boxes = B()
        keypoints = K()

    rows = tp.rows_from_result(1.5, R())
    assert rows[0]["track_id"] == 7 and rows[0]["lw_x"] == 9.0 and rows[0]["rw_y"] == 11.0


def test_person_seen_only_briefly_is_not_chosen():
    """Like 1HLIHVfPiWE 82-83: a person in 2 frames with fast hands must not beat the person seen throughout."""
    brief = person(9, 0.0, True, T[30:32])
    for r in brief:
        r["lw_x"] += 300 if r is brief[1] else 0                      # very fast hands in those 2 frames
    tracks = {9: brief, 1: person(1, 300.0, True, T)}
    tid, margin, cover, box, motion, n = cs.choose(tracks, 2.0, 7.0)
    assert tid == 1 and cover == 1.0 and n == 2


def test_tie_is_broken_by_where_the_signer_usually_is():
    """Caroline on the left, Alex on the right; a 1-s "No." by Caroline with still hands for both."""
    times = [i / 10 for i in range(0, 201)]
    caroline = person(1, 0.0, True, times[:100]) + person(1, 0.0, False, times[100:])
    alex = person(2, 400.0, False, times[:100]) + person(2, 400.0, False, times[100:150]) \
        + person(2, 400.0, True, times[150:])
    units = [dict(video="V", lines="1", signer="Caroline", start="1", end="8"),
             dict(video="V", lines="2", signer="Alex", start="16", end="19"),
             dict(video="V", lines="40", signer="Caroline", start="11", end="12")]
    plan = {r["lines"]: r for r in cs.plan_video(units, {1: caroline, 2: alex})}
    assert plan["1"]["track_id"] == 1 and plan["2"]["track_id"] == 2
    assert plan["40"]["track_id"] == 1 and "chosen_by_position" in plan["40"]["flags"]
    assert plan["40"]["x1"] == 0.0                                     # Caroline's box, on the left


def test_no_position_guess_without_a_nearby_clear_unit():
    """The signer's clear unit is 60 s away (camera may have moved): no guess, stays unclear."""
    times = [i / 10 for i in range(0, 801)]
    caroline = person(1, 0.0, True, times[:100]) + person(1, 0.0, False, times[100:])
    alex = person(2, 400.0, False, times)
    units = [dict(video="V", lines="1", signer="Caroline", start="1", end="8"),
             dict(video="V", lines="40", signer="Caroline", start="70", end="71")]
    plan = {r["lines"]: r for r in cs.plan_video(units, {1: caroline, 2: alex})}
    assert "unclear_signer" in plan["40"]["flags"] and "chosen_by_position" not in plan["40"]["flags"]


def big(tid, x, w, moving, times, h=400.0):
    rows = person(tid, x, moving, times, h)
    for r in rows:
        r["x2"] = x + w
    return rows


def test_layout_change_splits_the_unit_into_shots():
    """Like 31FNb7MTR34 13: signer full screen, then a split screen with the interviewer on the left."""
    tracks = {1: big(1, 0.0, 600.0, True, T[:50]),             # 0-4.9 s: signer fills the screen
              2: big(2, 0.0, 300.0, False, T[50:]),            # 5-10 s: interviewer, left half, still
              3: big(3, 320.0, 300.0, True, T[50:])}           # 5-10 s: signer, right half
    assert cs.find_cuts(tracks) == [4.95]
    plan = cs.plan_video([dict(video="V", lines="13", signer="Troy", start="1", end="9")], tracks)
    assert [(r["shot"], r["n_shots"], r["track_id"]) for r in plan] == [(1, 2, 1), (2, 2, 3)]
    assert plan[1]["shot_start"] == 4.95 and plan[1]["x1"] > 270                 # box on the right half only
    assert all("box_too_big" not in r["flags"] for r in plan)


def test_renumbering_in_the_same_place_is_not_a_cut():
    tracks = {1: person(1, 0.0, True, T[:50]), 2: person(2, 0.0, True, T[50:])}
    assert cs.find_cuts(tracks) == []


def test_short_pieces_are_joined():
    assert cs.shots(0.0, 10.0, [0.4, 5.0, 5.5, 9.8]) == [(0.0, 5.0), (5.0, 10.0)]
    assert cs.shots(0.0, 0.8, [0.4]) == [(0.0, 0.8)]
    assert cs.shots(2.0, 4.0, [1.0, 6.0]) == [(2.0, 4.0)]


def test_missed_cut_is_flagged_box_too_big():
    """Same person number kept over a cut, but the box jumps from the left to the right: box_too_big."""
    rows = big(1, 0.0, 150.0, True, T[:50]) + big(1, 450.0, 150.0, True, T[50:])
    plan = cs.plan_video([dict(video="V", lines="1", signer="A", start="1", end="9")], {1: rows})
    assert len(plan) == 1 and "box_too_big" in plan[0]["flags"]


def test_number_handed_to_another_person_at_a_layout_change():
    """31FNb7MTR34 13 (real tracks): at 145.6 s the screen goes from Troy alone to a split screen; the tracker
    gives Troy's number to the interviewer (box slides left) and Troy gets a new number on the right."""
    tracks = {8: big(8, 150.0, 320.0, True, T[:50]) + big(8, 10.0, 300.0, False, T[50:]),
              43: big(43, 320.0, 270.0, True, T[50:])}
    assert cs.find_cuts(tracks) == [4.95]
    plan = cs.plan_video([dict(video="V", lines="13", signer="Troy", start="1", end="9")], tracks)
    assert [(r["shot"], r["track_id"]) for r in plan] == [(1, 8), (2, 43)]


def test_a_short_dropout_of_one_person_is_not_a_cut():
    """Two people on screen; one is missed by the detector for 0.3 s: still one shot."""
    gap = T[:40] + T[43:]
    tracks = {1: person(1, 0.0, True, T), 2: person(2, 400.0, False, gap)}
    assert cs.find_cuts(tracks) == []


def test_edge_trim_at_a_cut_next_to_the_other_turn():
    """Like 5XDn22CL-ig 57: the picture switches to Cordano 0.9 s before Alex's unit ends; Cordano's unit starts
    at Alex's end -> Alex's unit ends at the cut. The annotated times are kept."""
    units = [dict(video="V", lines="57", signer="Alex", start="2", end="6"),
             dict(video="V", lines="58", signer="Cordano", start="6", end="9")]
    tracks = {1: person(1, 0.0, True, T[:52]), 2: person(2, 400.0, True, T[52:])}   # cut at 5.15 s
    plan = {r["lines"]: r for r in cs.plan_video(units, tracks)}
    a = plan["57"]
    assert a["end"] == 5.15 and a["ann_end"] == "6" and a["trim"] == "end 0.85" and a["n_shots"] == 1
    assert plan["58"]["start"] == 6.0 and plan["58"]["trim"] == ""      # the cut is before 58 starts


def test_no_trim_without_a_neighbouring_turn_or_when_the_camera_goes_back_and_forth():
    u = dict(video="V", lines="1", signer="A", start="2", end="6")
    other = dict(video="V", lines="2", signer="B", start="6", end="9")
    assert cs.edge_trim(u, [u], [5.0]) == (2.0, 6.0, [], [])                       # nobody else near
    assert cs.edge_trim(u, [u, other], [4.5, 5.5]) == (2.0, 6.0, [], ["edge_back_and_forth"])
    assert cs.edge_trim(u, [u, other], [5.5])[1:3] == (5.5, ["end 0.50"])


def test_a_cut_before_a_short_unit_is_not_an_edge_cut():
    """31FNb7MTR34 6: a 0.5-s unit at 35.08 s; the cut at 33.69 s is before it, not near its end."""
    u = dict(video="V", lines="6", signer="Troy", start="35.083", end="35.625")
    prev = dict(video="V", lines="5", signer="Renca", start="33.75", end="34.958")
    assert cs.edge_trim(u, [prev, u], [33.688]) == (35.083, 35.625, [], [])
