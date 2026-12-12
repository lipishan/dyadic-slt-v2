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
