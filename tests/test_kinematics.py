"""RQ2-B: features/kinematics.py (wrist kinematics from the body stream) and eval/analyses.py kinematics."""
import csv
import os
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("yaml")

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "features"))
import kinematics  # noqa: E402
from eval import analyses  # noqa: E402


def body_with_wrists(left, right):
    """left / right: (T, 2) wrist tracks -> body (T, 14) with the other 5 points at 0"""
    b = np.zeros((len(left), 7, 2))
    b[:, 5], b[:, 6] = left, right
    return b.reshape(len(left), 14)


def test_path_extent_and_missing_frames():
    T = 11
    left = np.stack([np.linspace(0, 1, T), np.zeros(T)], 1)          # moves 1 unit to the right
    right = np.zeros((T, 2))                                           # still
    k = kinematics.kinematics(body_with_wrists(left, right).reshape(T, 7, 2), seconds=2.0, n_words=4)
    assert abs(k["path"] - 1.0) < 1e-9 and k["valid_frac"] == 1.0 and k["sec_per_word"] == 0.5
    assert k["extent"] == 0.0                                         # all points on one line (y range 0)
    left2 = left.copy()
    left2[5] = -9999                                                   # a missing frame breaks two steps
    k2 = kinematics.kinematics(body_with_wrists(left2, right).reshape(T, 7, 2), seconds=2.0, n_words=4)
    assert abs(k2["path"] - 0.8) < 1e-9 and abs(k2["valid_frac"] - 10 / 11) < 1e-9


def test_script_reads_npz_and_writes_one_row_per_unit(tmp_path):
    rows = []
    for k in range(3):
        T = 20
        left = np.stack([np.linspace(0, k + 1, T), np.linspace(0, 1, T)], 1)
        np.savez(tmp_path / f"u{k}.npz", body_posture=body_with_wrists(left, np.zeros((T, 2))).astype(np.float32))
        rows.append(dict(id=f"u{k}", frames=T, npz=f"u{k}.npz", crop_ok=True))
    with open(tmp_path / "streams.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(tmp_path / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "video", "split", "start", "end", "text"])
        w.writeheader()
        for k in range(3):
            w.writerow(dict(id=f"u{k}", video="v", split="test", start=0, end=2, text="a b"))
        w.writerow(dict(id="no_file", video="v", split="test", start=0, end=1, text="a"))
    kinematics.main(["--streams", str(tmp_path / "streams.csv"), "--units", str(tmp_path / "units.csv"),
                     "--out", str(tmp_path / "kin.csv")])
    out = list(csv.DictReader(open(tmp_path / "kin.csv")))
    assert [r["id"] for r in out] == ["u0", "u1", "u2"]
    paths = [float(r["path"]) for r in out]
    assert paths[0] < paths[1] < paths[2]


def test_gain_vs_kinematics(tmp_path, capsys):
    """Planted: the less time per word (reduced signing), the larger the memory gain -> negative Spearman."""
    ev = tmp_path / "eval_test"
    ev.mkdir()
    kin, rows = [], []
    for v in range(10):
        for k in range(6):
            uid = f"v{v}_{k}"
            spw = 0.2 + 0.1 * k
            kin.append(dict(id=uid, video=f"v{v}", split="test", words=2, seconds=2 * spw, path=1, extent=1,
                            sec_per_word=spw, path_per_word=0.5, valid_frac=1.0 if k else 0.2))
            rows.append(dict(id=uid, video=f"v{v}", ref="a b", logp=-2.0, logp_nomem=-2.0 - 2 * (1.0 - spw)))
    for name, data in (("kin.csv", kin), ("eval_test/units.csv", rows)):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    res = analyses.main(["kinematics", "--eval", str(ev), "--kin", str(tmp_path / "kin.csv"), "--n", "100"])
    out = capsys.readouterr().out
    assert res["sec_per_word"][0] < -0.99 and "50 targets with kinematics" in out   # valid_frac < 0.5 left out
