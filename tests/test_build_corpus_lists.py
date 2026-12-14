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


def test_jsonl_split_files_with_ids_holding_video_and_times(tmp_path, capsys):
    tr = tmp_path / "train.jsonl"
    va = tmp_path / "valid.jsonl"
    tr.write_text("\n".join(json.dumps(r) for r in [
        {"id": "--6bmFM9wT4-00:00:06.320-00:00:07.440", "text": "hello everyone.", "num_frames": 33},
        {"id": "--6bmFM9wT4-00:00:07.440-00:00:10.020", "text": "welcome.", "num_frames": 78},
        {"id": "AAA-00:00:01.000-00:00:02.000", "text": "shared video", "num_frames": 30},
        {"id": "no-times-here", "text": "x"}]) + "\n")
    va.write_text(json.dumps({"id": "AAA-00:00:05.000-00:00:06.000", "text": "leak", "num_frames": 30}) + "\n")
    st = tmp_path / "streams.csv"
    st.write_text("id,frames,npz,crop_ok\n--6bmFM9wT4-00:00:06.320-00:00:07.440,33,x.npz,True\n")
    bc.main(["--name", "y", "--jsonl", f"train={tr}", f"valid={va}", "--history", "none", "--spans",
             "--streams", str(st), "--out_dir", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "1 clip ids without" in out and "WARNING: 1 videos are in more than one split" in out
    assert "1 of 4 captions have one" in out
    t = {e["id"]: e for e in read(tmp_path / "out" / "y_train.jsonl")}
    e = t["--6bmFM9wT4-00:00:07.440-00:00:10.020"]
    assert e["video"] == "--6bmFM9wT4" and e["start"] == 7.44 and e["end"] == 10.02 and e["history"] == []
    assert [x["id"] for x in read(tmp_path / "out" / "y_valid.jsonl")] == ["AAA-00:00:05.000-00:00:06.000"]
    spans = [x for x in read(tmp_path / "out" / "y_train_mixed.jsonl") if "parts" in x]
    assert spans and spans[0]["text"] == "hello everyone. welcome."


def test_spans_with_self_memory_and_valid_spans(tmp_path):
    rows = [("s1", "Y1", "0", "2", "one", "train"), ("s2", "Y1", "2.5", "4", "two", "train"),
            ("s3", "Y1", "4.2", "6", "three", "train"), ("s4", "Y1", "6.1", "8", "four", "train"),
            ("v1", "Y2", "0", "2", "five", "dev"), ("v2", "Y2", "2.2", "3", "six", "dev")]
    p = tmp_path / "t.tsv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["vid", "yid", "start", "end", "raw-text", "split"])
        w.writerows(rows)
    bc.main(["--name", "o", "--table", str(p), "--out_dir", str(tmp_path / "out"), "--history", "self", "--spans"])
    spans = [e for e in read(tmp_path / "out" / "o_train_mixed.jsonl") if "parts" in e]
    assert spans
    for sp in spans:
        first = float(sp["start"])
        mem = [u for h in sp["history"] for u in h["units"]]
        assert not set(mem) & set(sp["parts"])                           # nothing inside the span
        single = {e["id"]: e for e in read(tmp_path / "out" / "o_train.jsonl")}
        assert sp["history"] == single[sp["parts"][0]]["history"] and all(h["end"] <= first for h in sp["history"])
    vm = read(tmp_path / "out" / "o_valid_mixed.jsonl")
    assert len(vm) == 3 and [e["parts"] for e in vm if "parts" in e] == [["v1", "v2"]]
