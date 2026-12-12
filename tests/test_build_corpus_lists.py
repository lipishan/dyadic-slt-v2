import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import build_corpus_lists as bc  # noqa: E402

ROWS = [  # vid, yid, start, end, raw-text, split
    ("c1", "Y1", "00:00:01.000", "00:00:03.000", "hello there", "train"),
    ("c2", "Y1", "00:00:03.500", "00:00:05.000", "good news", "train"),
    ("c3", "Y1", "00:00:04.900", "00:00:07.000", "overlaps c2", "train"),
    ("c4", "Y2", "00:00:00.000", "00:00:02.000", "other video", "dev"),
    ("c5", "Y3", "00:00:00.000", "00:00:02.000", "dyadic video", "test"),
]


def table(tmp_path):
    p = tmp_path / "t.tsv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["vid", "yid", "start", "end", "raw-text", "split"])
        w.writerows(ROWS)
    return str(p)


def read(p):
    return [json.loads(l) for l in open(p)]


def test_openasl_self_history_is_causal_and_exclusions_apply(tmp_path):
    ex = tmp_path / "ex.txt"
    ex.write_text("Y3\n")
    bc.main(["--name", "o", "--table", table(tmp_path), "--out_dir", str(tmp_path / "out"), "--exclude_videos", str(ex)])
    tr = {e["id"]: e for e in read(tmp_path / "out" / "o_train.jsonl")}
    assert [h["units"] for h in tr["c3"]["history"]] == [["c1"]]          # c2 ends after c3 starts: not in memory
    assert [(h["units"], h["dist"], h["rel"]) for h in tr["c2"]["history"]] == [(["c1"], 1, "self")]
    assert tr["c1"]["history"] == []
    assert [e["id"] for e in read(tmp_path / "out" / "o_valid.jsonl")] == ["c4"]
    assert not os.path.exists(tmp_path / "out" / "o_test.jsonl")
    assert len(list(csv.DictReader(open(tmp_path / "out" / "o_units.csv")))) == 4


def test_ytasl_spans_and_video_split(tmp_path):
    bc.main(["--name", "y", "--table", table(tmp_path), "--out_dir", str(tmp_path / "out"), "--split_col", "",
             "--history", "none", "--spans", "--valid_fraction", "0.34", "--span_gap", "1.0", "--seed", "1"])
    tr = read(tmp_path / "out" / "y_train.jsonl")
    va = read(tmp_path / "out" / "y_valid.jsonl")
    assert {e["video"] for e in tr}.isdisjoint({e["video"] for e in va}) and all(e["history"] == [] for e in tr + va)
    mixed = read(tmp_path / "out" / "y_train_mixed.jsonl")
    spans = [e for e in mixed if "parts" in e]
    assert len(mixed) == len(tr) + len(spans) and spans
    for s in spans:
        assert len(s["parts"]) >= 2 and s["id"] == "+".join(s["parts"])
    assert any(e["video"] == "Y1" for e in tr)
    s = next(s for s in spans if s["parts"][:2] == ["c1", "c2"])
    assert s["text"].startswith("hello there good news") and s["start"] == 1.0


def test_seconds():
    assert bc.seconds("01:02:03.5") == 3723.5 and bc.seconds("7.25") == 7.25
