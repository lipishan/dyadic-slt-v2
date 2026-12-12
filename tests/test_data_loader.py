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
    capped = DyadDataset(write_list(tmp_path, ITEMS), fc, md, max_seconds=60, bank_cap=1)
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
