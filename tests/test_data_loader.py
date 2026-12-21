import csv
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model.data import DyadDataset, collate  # noqa: E402


def make(tmp_path, n_frames):
    """Units A__1..A__4 (video A) and B__1, B__2 (video B) with features and compressed memory."""
    f = tmp_path / "shubert"
    (f / "shubert_feats").mkdir(parents=True)
    m = tmp_path / "mem"
    m.mkdir()
    rows = []
    for uid, n in n_frames.items():
        np.save(f / "shubert_feats" / f"{uid}.npy", np.full((12, n, 4), 1.0, dtype=np.float32))
        k = min(n, 3)
        np.savez(m / f"{uid}.npz", pieces=np.full((12, k, 4), 2.0, dtype=np.float16), counts=np.ones(k), starts=np.arange(k))
        rows.append((uid, n, f"shubert_feats/{uid}.npy"))
    with open(f / "features.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "frames", "file"])
        w.writerows(rows)
    return str(f / "features.csv"), str(m)


def H(units, rel, dist, same=False):
    return dict(units=units, rel=rel, dist=dist, same_turn=same)


def write_list(tmp_path, items):
    p = tmp_path / "train.jsonl"
    p.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return str(p)


ITEMS = [dict(id="A__3", video="A", text="three", start=0, end=10,
              history=[H(["A__2"], "self", 0, True), H(["A__1"], "partner", 1)]),
         dict(id="A__4", video="A", text="four", start=10, end=90, history=[H(["A__3"], "partner", 1)]),
         dict(id="B__2", video="B", text="b two", start=0, end=5, history=[H(["B__1", "missing__1"], "partner", 1)])]


def test_example_shapes_memory_order_and_caps(tmp_path):
    fc, md = make(tmp_path, {"A__1": 5, "A__2": 2, "A__3": 7, "A__4": 4, "B__1": 6, "B__2": 3})
    ds = DyadDataset(write_list(tmp_path, ITEMS), fc, md, max_seconds=60)
    assert [r["id"] for r in ds.items] == ["A__3", "B__2"] and ds.skipped["too long"] == 1
    ex = ds[0]
    assert ex["target"].shape == (12, 7, 4)
    assert [(e["rel"], e["dist"], e["same_turn"], e["pieces"].shape[1]) for e in ex["memory"]] == [(0, 0, True, 2), (1, 1, False, 3)]
    assert ds[1]["memory"][0]["pieces"].shape[1] == 3                 # missing unit skipped, the rest kept
    capped = DyadDataset(write_list(tmp_path, ITEMS), fc, md, max_seconds=60, max_history=1)
    assert len(capped[0]["memory"]) == 1 and capped[0]["memory"][0]["same_turn"]
    assert DyadDataset(write_list(tmp_path, ITEMS), fc, md, memory=False)[0]["memory"] == []


def test_collate_pads_and_masks(tmp_path):
    fc, md = make(tmp_path, {"A__1": 5, "A__2": 2, "A__3": 7, "A__4": 4, "B__1": 6, "B__2": 3})
    ds = DyadDataset(write_list(tmp_path, ITEMS), fc, md, max_seconds=60)
    b = collate([ds[0], ds[1]])
    assert b["target"].shape == (2, 12, 7, 4) and b["target_mask"].sum(1).tolist() == [7, 3]
    assert b["mem"].shape == (2, 2, 12, 3, 4) and b["mem_mask"].tolist() == [[True, True], [True, False]]
    assert b["mem_piece_mask"][0, 0].tolist() == [True, True, False] and b["rel"].tolist() == [[0, 1], [1, 0]]


def test_swapped_memory_comes_from_another_conversation(tmp_path):
    fc, md = make(tmp_path, {"A__1": 5, "A__2": 2, "A__3": 7, "A__4": 4, "B__1": 6, "B__2": 3})
    ds = DyadDataset(write_list(tmp_path, ITEMS), fc, md, max_seconds=60, swap_memory=True)
    by = {r["id"]: r for r in ds.items}
    assert all(u.startswith("B__") or u.startswith("missing") for h in by["A__3"]["history"] for u in h["units"])
    assert all(u.startswith("A__") for h in by["B__2"]["history"] for u in h["units"])


def test_swapped_video_and_mem_texts(tmp_path):
    fc, md = make(tmp_path, {"A__1": 5, "A__2": 2, "A__3": 7, "A__4": 4, "B__1": 6, "B__2": 3})
    ds = DyadDataset(write_list(tmp_path, ITEMS), fc, md, swap_video=True)
    by = {r["id"]: r for r in ds.items}
    assert by["A__3"]["parts"][0].startswith("B__") and by["B__2"]["parts"][0].startswith("A__")
    assert by["A__3"]["history"] == ITEMS[0]["history"]                # memory untouched
    texts = {"A__1": "hello", "A__2": "you", "B__1": "b one"}
    ds = DyadDataset(write_list(tmp_path, ITEMS), fc, md, max_seconds=60, mem_texts=texts)
    assert [e["text"] for e in ds[0]["memory"]] == ["you", "hello"] and ds[1]["memory"][0]["text"] == "b one"
    b = collate([ds[0], ds[1]])
    assert b["mem_texts"] == [["you", "hello"], ["b one"]]


def test_multi_caption_spans_join_in_time(tmp_path):
    fc, md = make(tmp_path, {"A__1": 5, "A__2": 2})
    items = [dict(id="A__1+2", video="A", text="x", start=0, end=4, parts=["A__1", "A__2"])]
    ds = DyadDataset(None, fc, md, items=items)
    assert ds[0]["target"].shape == (12, 7, 4) and ds.frames(0) == 7 and ds[0]["memory"] == []


def test_streams_mode(tmp_path):
    s = tmp_path / "s"
    s.mkdir()
    rows = []
    for uid, T in (("A__1", 5), ("A__2", 3)):
        np.save(s / f"{uid}_face.npy", np.ones((T, 384), "float32"))
        np.save(s / f"{uid}_hand1.npy", np.ones((T, 384), "float32"))
        np.save(s / f"{uid}_hand2.npy", np.ones((T + 1, 384), "float32"))      # one frame longer: trimmed
        np.save(s / f"{uid}_pose.npy", np.ones((T, 7, 2), "float32"))
        rows.append((uid, T, f"{uid}_face.npy", f"{uid}_hand1.npy", f"{uid}_hand2.npy", f"{uid}_pose.npy"))
    with open(s / "streams.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "frames", "face", "hand1", "hand2", "body"])
        w.writerows(rows)
    items = [dict(id="A__1", video="A", text="x", start=0, end=1), dict(id="A__2", video="A", text="y", start=1, end=2)]
    ds = DyadDataset(None, str(s / "streams.csv"), mode="streams", items=items)
    b = collate([ds[0], ds[1]])
    assert b["face"].shape == (2, 5, 384) and b["right_hand"].shape == (2, 5, 384) and b["body"].shape == (2, 5, 14)
    assert b["target_mask"].sum(1).tolist() == [5, 3] and b["mem"].shape[1] == 0


def test_length_batches_respect_size_and_frame_budget(tmp_path):
    from model.data import LengthBatches
    n = {f"A__{i}": f for i, f in enumerate([10, 50, 12, 48, 11, 300], 1)}
    fc, md = make(tmp_path, n)
    items = [dict(id=u, video="A", text="x", start=0, end=1) for u in n]
    ds = DyadDataset(None, fc, md, items=items)
    s = LengthBatches(ds, batch_size=2, max_tokens=110, shuffle=False)
    got = [sorted(ds.frames(i) for i in b) for b in s]
    assert got == [[10, 11], [12, 48], [50], [300]]
    assert sorted(i for b in s for i in b) == list(range(6))
    t = LengthBatches(ds, batch_size=2, max_tokens=110, shuffle=True)
    t.set_epoch(3)
    assert sorted(i for b in t for i in b) == list(range(6))


def test_streams_mode_reads_npz_clips(tmp_path):
    s = tmp_path / "s"
    s.mkdir()
    for uid, T in (("c1", 6), ("c2", 4)):
        np.savez(s / f"{uid}.npz", face=np.ones((T, 384), np.float16), left_hand=np.ones((T, 384), np.float16),
                 right_hand=np.ones((T, 384), np.float16), body_posture=np.ones((T, 14), np.float32),
                 mouth=np.zeros((T, 384), np.float16))
    with open(s / "streams.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "frames", "npz", "crop_ok"])
        w.writerows([("c1", 6, "c1.npz", "True"), ("c2", 4, "c2.npz", "True")])
    items = [dict(id="c1", video="Y", text="x", start=0, end=1),
             dict(id="c1+c2", video="Y", text="x y", start=0, end=2, parts=["c1", "c2"])]
    ds = DyadDataset(None, str(s / "streams.csv"), mode="streams", items=items)
    b = collate([ds[0], ds[1]])
    assert b["face"].shape == (2, 10, 384) and b["body"].shape == (2, 10, 14)
    assert b["target_mask"].sum(1).tolist() == [6, 10]


def test_batch_cost_counts_the_target_too(tmp_path):
    from model.data import LengthBatches
    n = {"A__1": 10, "A__2": 10, "A__3": 10, "A__4": 10}
    fc, md = make(tmp_path, n)
    ds = DyadDataset(None, fc, md, items=[dict(id=u, video="A", text="x", start=0, end=1) for u in n])
    # frames alone: all four fit in a 40 budget; with a 30-token target on A__4 its cost is 30
    s = LengthBatches(ds, batch_size=16, max_tokens=40, shuffle=False, tgt_lens=[2, 3, 4, 30])
    assert s.lengths == [10, 10, 10, 30]
    got = [sorted(s.lengths[i] for i in b) for b in s]
    assert got == [[10, 10, 10], [30]]                                   # 4 x 30 = 120 > 40
    assert all(len(b) * max(s.lengths[i] for i in b) <= 40 for b in s)
    one = LengthBatches(ds, batch_size=16, max_tokens=5, shuffle=False, tgt_lens=[0, 0, 0, 0])
    assert len(one) == 4                                                  # a clip above the budget: alone, kept
    # Qwen (2026-12-21): memory, video and target are ONE sequence: cost = memory + frames + target + fixed tokens
    q = LengthBatches(ds, batch_size=16, max_tokens=100, shuffle=False, tgt_lens=[2, 3, 4, 30],
                      extra_lens=[5, 0, 0, 7], one_sequence=True, fixed_tokens=5)
    assert q.lengths == [10 + 5 + 2 + 5, 10 + 3 + 5, 10 + 4 + 5, 10 + 7 + 30 + 5]
    assert all(len(b) * max(q.lengths[i] for i in b) <= 100 for b in q)

