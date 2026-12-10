import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import edge_trim as et  # noqa: E402

# like 5XDn22CL-ig 57: Alex ends at 353.14, Cordano's next unit starts at 353.14, picture switches at 352.2
UNITS = [dict(video="V", lines="56", signer="Cordano", start="346.3", end="349.48"),
         dict(video="V", lines="57", signer="Alex", start="350.86", end="353.14"),
         dict(video="V", lines="58", signer="Cordano", start="353.14", end="358.56")]


def test_switch_before_the_next_turn_is_a_candidate():
    end = [x for x in et.candidates(UNITS, [352.2]) if x["lines"] == "57"]
    assert len(end) == 1 and end[0]["side"] == "end" and end[0]["trim"] == 0.94 and end[0]["other"] == "58 Cordano"


def test_no_candidate_without_a_neighbouring_turn():
    alone = [dict(video="V", lines="1", signer="Alex", start="10", end="20")]
    assert et.candidates(alone, [19.0]) == []
    assert all(x["lines"] != "57" for x in et.candidates(UNITS, [355.0]))        # cut after 57 ended


def test_sample_takes_up_to_four_per_size_bin():
    cands = [dict(video="V", lines=str(i), signer="A", side="end", cut=1.0, trim=t, other="x")
             for i, t in enumerate([0.1, 0.2, 0.3, 0.4, 0.45, 0.7, 1.2, 2.0, 2.5])]
    s = et.sample(cands)
    assert len(s) == 4 + 1 + 1 + 2 and s == et.sample(cands)
    page = et.build_page(s, {})
    assert page.count("class='card'") == 8 and "edge_trim_answers.csv" in page


def test_cut_outside_the_unit_is_no_candidate():
    u = [dict(video="V", lines="6", signer="Troy", start="35.083", end="35.625"),
         dict(video="V", lines="5", signer="Renca", start="33.75", end="34.958")]
    assert [x for x in et.candidates(u, [33.688]) if x["lines"] == "6"] == []
