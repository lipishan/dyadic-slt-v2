import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import check_dyadic_ready as cdr  # noqa: E402


def E(i, video, start, end, history=()):
    return dict(id=i, video=video, start=start, end=end, text="t", history=list(history))


def H(*units):
    return dict(units=list(units), rel="partner", dist=1)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def setup(tmp_path, leak=False):
    lists = tmp_path / "lists"
    lists.mkdir()
    write_jsonl(lists / "d_train.jsonl", [E("V__1", "V", 0, 2), E("V__2", "V", 3, 70, [H("V__1")]),
                                          E("V__3", "V", 71, 73, [H("V__2"), H("V__9")])])
    write_jsonl(lists / "d_valid.jsonl", [E("W__1", "W", 0, 2), E("W__2", "W", 3, 5, [H("W__1")])])
    write_jsonl(lists / "d_test.jsonl", [E("X__1", "X", 0, 100), E("X__2", "X", 101, 103, [H("X__1")])])
    (tmp_path / "streams.csv").write_text("id,frames,npz\n" + "".join(
        f"{u},{f},{u}.npz\n" for u, f in [("V__1", 60), ("V__2", 2010), ("V__3", 60), ("W__1", 60),
                                         ("W__2", 60), ("X__1", 3000), ("X__2", 60)]))
    other = tmp_path / "other"
    other.mkdir()
    write_jsonl(other / "ytasl_train.jsonl", [dict(id="Q-1", video="W" if leak else "Q", text="x")])
    cfg = tmp_path / "data.yaml"
    cfg.write_text(f"data:\n  train: {lists / 'd_train.jsonl'}   # comment\n  features: {tmp_path / 'streams.csv'}\n"
                   "  mode: streams\n")
    return ["--lists", str(lists), "--name", "d", "--streams", str(tmp_path / "streams.csv"),
            "--other_lists", str(other), "--config", str(cfg)]


def test_ready_and_counts(tmp_path, capsys):
    assert cdr.main(setup(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "OK: none of the 3 dyadic videos" in out
    # train: V__2 is 67 s (over 60), V__3 remembers V__9 which has no stream file
    assert "train: targets 3, usable 2, over 60 s 1" in out
    assert "memory units without stream file (counted per target) 1" in out
    assert "memory entries with no unit left 1" in out
    assert "units without a stream file (distinct, targets and memory): 1: V__9" in out
    assert "test: targets 2, usable 2" in out          # long test units are scored (windows), not dropped
    assert "READY" in out


def test_leak_is_reported(tmp_path, capsys):
    assert cdr.main(setup(tmp_path, leak=True)) == 1
    assert "LEAK: 1 dyadic videos" in capsys.readouterr().out


def test_missing_stream_file_for_a_target(tmp_path, capsys):
    args = setup(tmp_path)
    s = tmp_path / "streams.csv"
    s.write_text("\n".join(l for l in s.read_text().splitlines() if not l.startswith("W__2")) + "\n")
    cdr.main(args)
    assert "valid: targets 2, usable 1, no stream file 1" in capsys.readouterr().out


def test_split_report_memory_frames():
    items = [E("A__2", "A", 0, 1, [H("A__1"), H("A__0")])]
    n, mem, ratios = cdr.split_report(items, {"A__2": 30, "A__1": 40, "A__0": 50}, 60)
    assert mem == [(90, "A__2")] and ratios == [30.0] and n["usable"] == 1


def test_frame_check_uses_clip_times(tmp_path):
    clips = tmp_path / "clips.csv"
    clips.write_text("video,lines,clip_start,clip_end\nA,2,0.0,2.0\nA,3,,\n")
    secs = cdr.read_clip_seconds(str(clips))
    assert secs == {"A__2": 2.0}
    missing = set()
    _, _, ratios = cdr.split_report([E("A__2", "A", 0, 1), E("A__3", "A", 5, 6, [H("A__1")])],
                                    {"A__2": 60, "A__3": 30}, 60, secs, missing)
    assert ratios == [30.0, 30.0]          # clip time (2 s) for A__2; annotation time for A__3 (no clip times)
    assert missing == {"A__1"}
