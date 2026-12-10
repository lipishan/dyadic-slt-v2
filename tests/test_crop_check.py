import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import crop_check as cc  # noqa: E402

ROWS = [dict(video="V", lines="82-83", signer="Caroline", start="317.1", end="322.6", x1="0", y1="0",
             x2="406.5", y2="406.7", flags="tracking_lost"),
        dict(video="V", lines="84", signer="Caroline", start="322.6", end="328.1", x1="0", y1="0",
             x2="411.8", y2="407.5", flags="")]


def test_only_flagged_units_get_a_card_with_three_times():
    cards = cc.cards_from_plan(ROWS)
    assert [c["lines"] for c in cards] == ["82-83"]
    t = cc.times(cards[0])
    assert t[0] > 317.1 and t[2] < 322.6 and abs(t[1] - 319.85) < 1e-9


def test_still_command_draws_the_box():
    cmd = cc.still_cmd("ffmpeg", "v.mp4", 319.85, ("0", "0", "406.5", "406.7"), "o.jpg")
    assert "drawbox=x=0:y=0:w=406:h=406:color=red@0.9:t=4,scale=360:-2" in cmd and cmd[-1] == "o.jpg"


def test_page_has_cards_buttons_and_download():
    page = cc.build_page(cc.cards_from_plan(ROWS), {"V|82-83": ["a.jpg", "b.jpg", "c.jpg"]}, {"V": (1280, 720)})
    assert page.count("class='card'") == 1 and "tracking_lost" in page and "b.jpg" in page
    assert page.count("data-vw='1280'") == 1 and "onmousedown" in page          # only the middle picture
    assert page.count("class='ov'") == 1 and "border:3px solid #0af" in page    # your box is drawn in blue
    assert all(v in page for v, _ in cc.OPTIONS) and "crop_check_answers.csv" in page


def test_pictures_are_inlined(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(b"\xff\xd8hello")
    assert cc.inline(str(p)).startswith("data:image/jpeg;base64,/9ho")


def test_multi_shot_cards_have_their_own_ids():
    shots = [dict(ROWS[1], lines="13", shot=k, n_shots=2, shot_start=a, shot_end=b, flags=f)
             for k, a, b, f in ((1, 100.0, 110.0, ""), (2, 110.0, 130.0, "box_too_big"))]
    assert [cc.card_id(r) for r in cc.cards_from_plan(shots)] == ["V|13|2"]
    assert len(cc.cards_from_plan(shots, {("V", "13")})) == 2                 # answered before: both shots again
    assert cc.card_id(ROWS[0]) == "V|82-83" and abs(cc.times(shots[1])[1] - 120.0) < 1e-9
    page = cc.build_page(cc.cards_from_plan(shots), {})
    assert "shot 2 of 2" in page and "video,lines,shot,answer" in page


def test_only_cards_with_a_given_answer(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text('video,lines,shot,answer\n"V","82-83","","wrong_person"\n"V","13","2","wrong_person"\n'
                 '"V","84","","ok"\n', encoding="utf-8")
    shots = [dict(ROWS[1], lines="13", shot=k, n_shots=2) for k in (1, 2)]
    got = cc.only_answered(ROWS + shots, str(p), "wrong_person")
    assert [cc.card_id(r) for r in got] == ["V|82-83", "V|13|2"]


def test_command_line_accepts_only_and_answer(tmp_path):
    """Runs the script itself (the --only option once existed in the code but not on the command line)."""
    import subprocess
    plan = tmp_path / "plan.csv"
    plan.write_text("video,lines,signer,start,end,x1,y1,x2,y2,flags,shot,n_shots\n"
                    "V,1,A,1,3,0,0,10,10,,1,1\nV,2,A,4,6,0,0,10,10,unclear_signer,1,1\n", encoding="utf-8")
    ans = tmp_path / "a.csv"
    ans.write_text('video,lines,shot,answer\n"V","1","","wrong_person"\n', encoding="utf-8")
    out = tmp_path / "p.html"
    script = os.path.join(os.path.dirname(__file__), "..", "features", "crop_check.py")
    res = subprocess.run([sys.executable, script, "--plan", str(plan), "--videos_dir", str(tmp_path), "--out", str(out),
                          "--only", str(ans), "--answer", "wrong_person", "--ffmpeg", "none"],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    page = out.read_text(encoding="utf-8")
    assert "data-id='V|1'" in page and "data-id='V|2'" not in page


def test_page_can_play_the_video_piece():
    page = cc.build_page(cc.cards_from_plan(ROWS), {"V|82-83": ["a.jpg", "b.jpg", "c.jpg"]}, {"V": (640, 360)},
                         {"V|82-83": "data:video/mp4;base64,AAAA"})
    assert "<video controls" in page and "data:video/mp4;base64,AAAA" in page


def test_new_only_skips_shots_with_a_saved_answer(tmp_path):
    """Runs the script: 0LHRu1v8Jsg 17 has a saved answer in decisions/crop_check/, V 99 does not."""
    import subprocess
    plan = tmp_path / "plan.csv"
    plan.write_text("video,lines,signer,start,end,x1,y1,x2,y2,flags,shot,n_shots,shot_start,shot_end\n"
                    "0LHRu1v8Jsg,17,A,1,5,0,0,30,30,unclear_signer,1,1,1,5\nV,99,A,1,5,0,0,30,30,low_motion,1,1,1,5\n",
                    encoding="utf-8")
    out = tmp_path / "p.html"
    script = os.path.join(os.path.dirname(__file__), "..", "features", "crop_check.py")
    res = subprocess.run([sys.executable, script, "--plan", str(plan), "--videos_dir", str(tmp_path), "--out", str(out),
                          "--new_only", "--ffmpeg", "none"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    page = out.read_text(encoding="utf-8")
    assert "data-id='V|99'" in page and "0LHRu1v8Jsg" not in page
