import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import index_features as ix  # noqa: E402


def test_streams_and_shubert_index(tmp_path):
    for d in ("face_feats", "hand_feats", "body_feats", "shubert_feats"):
        (tmp_path / d).mkdir()
    for i, T in (("V__1", 5), ("V__2_3", 4), ("V__9", 3)):
        np.save(tmp_path / "face_feats" / f"{i}_face.npy", np.zeros((T, 384)))
        np.save(tmp_path / "hand_feats" / f"{i}_hand1.npy", np.zeros((T + 1, 384)))
        if i != "V__9":                                               # one stream missing -> skipped
            np.save(tmp_path / "hand_feats" / f"{i}_hand2.npy", np.zeros((T, 384)))
        np.save(tmp_path / "body_feats" / f"{i}_pose.npy", np.zeros((T, 7, 2)))
        np.save(tmp_path / "shubert_feats" / f"{i}.npy", np.zeros((12, T, 8)))
    ix.main(["--dir", str(tmp_path), "--kind", "streams"])
    rows = list(csv.DictReader(open(tmp_path / "streams.csv")))
    assert [(r["id"], r["frames"], r["hand2"]) for r in rows] == [("V__1", "5", "hand_feats/V__1_hand2.npy"),
                                                                 ("V__2_3", "4", "hand_feats/V__2_3_hand2.npy")]
    ix.main(["--dir", str(tmp_path), "--kind", "shubert"])
    rows = list(csv.DictReader(open(tmp_path / "features.csv")))
    assert [(r["id"], r["frames"]) for r in rows] == [("V__1", "5"), ("V__2_3", "4"), ("V__9", "3")]


def make_npz(path, T, ok=True):
    np.savez(path, left_hand=np.full((T, 384), 1, np.float16), right_hand=np.full((T, 384), 2, np.float16),
             face=np.full((T, 384), 3, np.float16), upper_face=np.zeros((T, 384), np.float16),
             mouth=np.zeros((T, 384), np.float16), found=np.ones((T, 5), bool),
             body_posture=np.full((T, 14), 4, np.float32), frame_index=np.arange(T), fps=np.float64(30),
             num_frames_total=np.int64(T), signer_crop_ok=np.bool_(ok))


def test_npz_layout_index_and_reading(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    make_npz(tmp_path / "a" / "clip1.npz", 7)
    make_npz(tmp_path / "a" / "b" / "clip2.npz", 5, ok=False)
    ix.main(["--dir", str(tmp_path), "--kind", "npz"])
    rows = list(csv.DictReader(open(tmp_path / "streams.csv")))
    assert [(r["id"], r["frames"], r["npz"], r["crop_ok"]) for r in rows] == [
        ("clip1", "7", "a/clip1.npz", "True"), ("clip2", "5", "a/b/clip2.npz", "False")]
    import pytest
    pytest.importorskip("torch")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from model.data import read_index, read_streams
    idx = read_index(str(tmp_path / "streams.csv"))
    assert idx["clip2"]["crop_ok"] == "False" and os.path.isabs(idx["clip2"]["npz"])
    s = read_streams(idx["clip1"])
    assert {k: v.shape for k, v in s.items()} == {"face": (7, 384), "left_hand": (7, 384), "right_hand": (7, 384),
                                                  "body": (7, 14)}
    assert s["face"].dtype == np.float32 and s["left_hand"][0, 0] == 1 and s["right_hand"][0, 0] == 2
    assert s["face"][0, 0] == 3 and s["body"][0, 0] == 4


def test_npz_duplicate_ids_stop(tmp_path):
    import pytest
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    make_npz(tmp_path / "x" / "same.npz", 3)
    make_npz(tmp_path / "y" / "same.npz", 3)
    with pytest.raises(SystemExit):
        ix.main(["--dir", str(tmp_path), "--kind", "npz"])
