"""RQ2-C: data/make_tags.py (six per-turn tags, check sheet) and eval/analyses.py tags."""
import csv
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("yaml")

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from data import make_tags  # noqa: E402
from eval import analyses  # noqa: E402

COLS = ["video", "lines", "turn_id", "start", "end", "signer", "overlaps_partner", "likely_backchannel", "split",
        "target", "text"]
ROWS = [  # one conversation: Ann asks, Bob answers re-using "cooking", Ann's back-channel overlaps
    ("v1", "1", "t1", 0.0, 3.0, "Ann", "False", "False", "test", "yes", "Do you like cooking?"),
    ("v1", "2", "t2", 3.5, 7.0, "Bob", "True", "False", "test", "yes", "Yes, I love cooking with NAD friends there."),
    ("v1", "3", "t3", 6.0, 6.5, "Ann", "True", "True", "test", "yes", "Wow."),
    ("v1", "4", "t4", 7.5, 9.0, "Ann", "False", "False", "test", "yes", "Tell me about Paris."),
]


def write_dataset(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(ROWS)


def test_six_tags_from_english_and_times(tmp_path):
    write_dataset(tmp_path / "d.csv")
    tl = tmp_path / "train.jsonl"
    tl.write_text(json.dumps(dict(id="x", text="cooking friends love tell wow like")) + "\n")
    make_tags.main(["--dataset", str(tmp_path / "d.csv"), "--train_list", str(tl), "--test_list", "none",
                    "--out_dir", str(tmp_path / "out")])
    t = {r["id"]: r for r in csv.DictReader(open(tmp_path / "out" / "tags.csv"))}
    a, b, c, d = (t[f"v1__{k}"] for k in "1234")
    assert b["answers_partner"] == "1" and a["answers_partner"] == "0"          # Ann's line ends with "?"
    assert b["reuses_candidate"] == "1" and b["reuses_words"] == "cooking" and b["reuses_partner_units"] == "v1__1"
    assert b["fingerspelling_guess"] == "1" and "NAD" in b["fingerspelling_words"].split()
    assert d["fingerspelling_guess"] == "1" and "Paris" in d["fingerspelling_words"].split()
    assert b["pointing_guess"] == "1" and b["pointing_words"] == "there"
    assert c["backchannel"] == "1" and c["overlaps_partner"] == "1" and a["overlaps_partner"] == "0"
    sheet = list(csv.DictReader(open(tmp_path / "out" / "check_sheet_test.csv")))
    assert len(sheet) == 4 and {r["reuses_check"] for r in sheet if r["id"] != "v1__2"} == {"n/a"}
    # an existing sheet (with answers) is never overwritten
    (tmp_path / "out" / "check_sheet_test.csv").write_text("mine")
    make_tags.main(["--dataset", str(tmp_path / "d.csv"), "--test_list", "none", "--out_dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "check_sheet_test.csv").read_text() == "mine"


def test_tag_gains_with_code_guesses_and_with_checks(tmp_path, capsys):
    """Planted: units with the pointing tag gain 1 nat/word from memory, others 0."""
    ev = tmp_path / "eval_test"
    ev.mkdir()
    tags, rows, sheet = [], [], []
    for v in range(8):
        for k in range(4):
            uid = f"v{v}__{k}"
            point = k % 2 == 0
            tags.append({**{t: "0" for t in analyses.TAG_NAMES}, "id": uid, "pointing_guess": "1" if point else "0",
                         "answers_partner": "1" if k == 1 else "0"})
            rows.append(dict(id=uid, video=f"v{v}", ref="one two", logp=-2.0, logp_nomem=-4.0 if point else -2.0))
            sheet.append(dict(id=uid, pointing_check="yes" if point else "no", fingerspelling_check="",
                              reuses_check="n/a"))
    for name, data in (("tags.csv", tags), ("eval_test/units.csv", rows), ("sheet.csv", sheet)):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    res = analyses.main(["tags", "--eval", str(ev), "--tags", str(tmp_path / "tags.csv"), "--n", "200"])
    assert abs(res["pointing_guess"][0] - 1.0) < 1e-9 and abs(res["answers_partner"][0] + 2 / 3) < 1e-9
    res = analyses.main(["tags", "--eval", str(ev), "--tags", str(tmp_path / "tags.csv"), "--sheet",
                         str(tmp_path / "sheet.csv"), "--n", "200"])
    out = capsys.readouterr().out
    assert abs(res["pointing_guess"][0] - 1.0) < 1e-9 and "your check" in out
    assert "fingerspelling_guess" not in res                    # no answers yet: not computed
