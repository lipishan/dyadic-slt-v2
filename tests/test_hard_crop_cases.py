"""Tests for data/hard_crop_cases.py."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))
import hard_crop_cases as hc  # noqa: E402


def U(line, who, s, e, bc="False"):
    return dict(video="V", lines=str(line), signer=who, start=str(s), end=str(e),
                likely_backchannel=bc, text=f"text {line}")


def test_cases():
    turns = [U(1, "Ann", 0, 10), U(2, "Bob", 8, 15),          # 2 s simultaneous -> case 2
             U(3, "Ann", 16, 17, bc="True"), U(4, "Bob", 15.5, 20),   # back-channel -> ignored
             U(5, "Ann", 21, 25), U(6, "Bob", 24.5, 30),      # 0.5 s overlap -> below 1 s
             U(7, "Lorne and Emily", 31, 33)]                 # case 1
    rows = hc.find_cases(turns)
    assert [(r["case"], r["lines"]) for r in rows] == [("simultaneous_signing", "1 + 2"),
                                                       ("several_people_label", "7")]
    assert rows[0]["overlap_s"] == 2.0 and rows[0]["link"].endswith("t=8s")
