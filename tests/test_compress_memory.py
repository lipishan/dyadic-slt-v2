import csv
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))
import compress_memory as cm  # noqa: E402


def blocks(sizes, d=8, noise=0.01, seed=0):
    """Frames made of constant blocks (like held signs) with a little noise."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(len(sizes), d))
    return np.concatenate([centres[i] + noise * rng.normal(size=(n, d)) for i, n in enumerate(sizes)])


def test_merging_finds_the_blocks_and_keeps_order():
    x = blocks([5, 9, 3, 7])
    assert cm.merge_groups(x, 4) == [(0, 5), (5, 14), (14, 17), (17, 24)]


def test_short_units_keep_all_frames_and_groups_cover_everything():
    assert cm.merge_groups(np.ones((3, 4)), 16) == [(0, 1), (1, 2), (2, 3)]
    g = cm.merge_groups(np.random.default_rng(1).normal(size=(200, 8)), 16)
    assert len(g) == 16 and g[0][0] == 0 and g[-1][1] == 200 and all(a[1] == b[0] for a, b in zip(g, g[1:]))


def test_pieces_are_the_mean_of_their_frames_over_every_layer():
    f = np.stack([blocks([4, 6], seed=s) for s in range(12)])          # (12, 10, 8)
    f[:] = f[0]                                                         # same grouping signal on every layer
    pieces, counts, starts = cm.compress(f, 2)
    assert pieces.shape == (12, 2, 8) and list(counts) == [4, 6] and list(starts) == [0, 4]
    assert np.allclose(pieces[:, 1], f[:, 4:].mean(1), atol=1e-2)


def test_command_line_end_to_end(tmp_path):
    feats = tmp_path / "shubert"
    (feats / "shubert_feats").mkdir(parents=True)
    rows = []
    for i, n in enumerate((40, 7)):
        np.save(feats / "shubert_feats" / f"V__{i}.npy", np.random.default_rng(i).normal(size=(12, n, 16)).astype("float32"))
        rows.append((f"V__{i}", n, f"shubert_feats/V__{i}.npy"))
    with open(feats / "features.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "frames", "file"])
        w.writerows(rows)
    script = os.path.join(os.path.dirname(__file__), "..", "features", "compress_memory.py")
    out = tmp_path / "mem"
    res = subprocess.run([sys.executable, script, "--features", str(feats / "features.csv"), "--k", "16", "--out", str(out)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    z = np.load(out / "V__0.npz")
    assert z["pieces"].shape == (12, 16, 16) and z["pieces"].dtype == np.float16 and z["counts"].sum() == 40
    assert np.load(out / "V__1.npz")["pieces"].shape == (12, 7, 16)
    assert [r["pieces"] for r in csv.DictReader(open(out / "index.csv"))] == ["16", "7"]
