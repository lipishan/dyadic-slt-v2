import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import crop_sample as cs  # noqa: E402


def plan(n_videos=20, per=6):
    rows = []
    for v in range(n_videos):
        for u in range(per):
            base = dict(video=f"V{v}", lines=str(u), signer="A", start=str(u * 10), end=str(u * 10 + 8),
                        x1="0", y1="0", x2="100", y2="100", flags="unclear_signer" if u % 3 == 0 else "")
            if u == 1:
                rows += [dict(base, shot=1, n_shots=2, shot_start=10, shot_end=14),
                         dict(base, shot=2, n_shots=2, shot_start=14, shot_end=18, x1="200", x2="300")]
            else:
                rows.append(dict(base, shot=1, n_shots=1, shot_start=u * 10, shot_end=u * 10 + 8))
    return cs.units_of(rows)


def test_sample_is_fixed_half_flagged_and_spread():
    u = plan()
    s = cs.pick(u)
    assert s == cs.pick(u) and len(s) == 40
    assert sum(any(r["flags"] for r in u[k]) for k in s) == 20
    assert max(sum(1 for v, _ in s if v == x) for x in {v for v, _ in s}) <= cs.PER_VIDEO


def test_clip_draws_each_shot_box_while_it_is_on():
    u = plan()
    cmd = cs.clip_cmd("ffmpeg", "v.mp4", u[("V0", "1")], "o.mp4")
    vf = cmd[cmd.index("-vf") + 1]
    assert "enable='between(t,0.000,4.000)'" in vf and "x=200" in vf and "enable='between(t,4.000,8.000)'" in vf


def test_score_counts_found_and_missed_changes():
    u = plan()
    ans = [dict(video="V0", lines="1", change="yes", visible="yes", on_signer="yes", inside="yes"),
           dict(video="V0", lines="2", change="yes", visible="yes", on_signer="no", inside="yes"),
           dict(video="V0", lines="3", change="no", visible="yes", on_signer="yes", inside="no")]
    res = {name.split(" (")[0]: (r, t, w) for name, r, t, w in cs.score(u, ans)}
    assert res["change found"] == (1, 2, ["V0 2"])
    assert res["no false change"] == (1, 1, [])
    assert res["problem units that are flagged or trimmed"][:2] == (1, 2)   # V0 3 flagged, V0 2 not
    u[("V0", "2")][0]["trim"] = "end 0.80"                                       # trimmed at the edge: handled
    res = {name.split(" (")[0]: (r, t, w) for name, r, t, w in cs.score(u, ans)}
    assert res["change found"][:2] == (2, 2)
    page = cs.build_page([("V0", "1")], u, {"V0|1": "data:x"})
    assert page.count("class='card'") == 1 and "crop_sample_answers.csv" in page
