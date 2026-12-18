"""RQ2-B articulation: per-unit signing kinematics from the wrists in SHuBERT's body stream (plan §5B, Imai-style:
duration, hand path length, spatial extent). No ASL knowledge needed. The body stream has 7 points per frame (nose,
shoulders, elbows, wrists) in normalised signing-space units; wrists are points 5 and 6 (eval/windows.py); missing
points are <= -9000.

Per unit (both wrists, valid frames only):
  seconds          unit duration (end - start)
  path             summed frame-to-frame wrist movement (left + right)
  extent           signing space used: (5th-95th percentile range of x) * (same for y), both wrists together
  sec_per_word,    the same per English word of the unit (reduced signing = less time / movement for the same
  path_per_word    content)
  valid_frac       share of frames where both wrists were found

  python features/kinematics.py [--streams data-bin/dyadasl/shubert/streams.csv]
                                [--units data-bin/dyadasl/lists/dyadasl_v1.1_units.csv] [--out data-bin/dyadasl/kinematics.csv]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

WRISTS = (5, 6)
MISSING = -9000.0
PATH_COLUMNS = ("npz", "body")


def read_body(row):
    """streams.csv row -> body (T, 7, 2): from the npz (key body_posture) or SHuBERT's body_feats/ID_pose.npy"""
    if row.get("npz"):
        with np.load(row["npz"]) as z:
            b = np.asarray(z["body_posture"], dtype=np.float64)
    else:
        b = np.load(row["body"]).astype(np.float64)
    return b.reshape(len(b), 7, 2)


def kinematics(body, seconds, n_words):
    w = body[:, list(WRISTS)]                                  # (T, 2, 2)
    ok = ~(w <= MISSING).any(axis=(1, 2))
    out = dict(seconds=seconds, valid_frac=float(ok.mean()) if len(ok) else 0.0)
    good = w[ok]
    if len(good) >= 2:
        step = np.linalg.norm(np.diff(w, axis=0), axis=2).sum(axis=1)     # left + right, per frame pair
        both = ok[1:] & ok[:-1]
        out["path"] = float(step[both].sum())
        pts = good.reshape(-1, 2)
        rx = np.percentile(pts[:, 0], 95) - np.percentile(pts[:, 0], 5)
        ry = np.percentile(pts[:, 1], 95) - np.percentile(pts[:, 1], 5)
        out["extent"] = float(rx * ry)
    else:
        out["path"], out["extent"] = float("nan"), float("nan")
    n = max(n_words, 1)
    out["sec_per_word"] = seconds / n
    out["path_per_word"] = out["path"] / n
    return out


FIELDS = ["id", "video", "split", "words", "seconds", "path", "extent", "sec_per_word", "path_per_word", "valid_frac"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", default="data-bin/dyadasl/shubert/streams.csv")
    ap.add_argument("--units", default="data-bin/dyadasl/lists/dyadasl_v1.1_units.csv")
    ap.add_argument("--out", default="data-bin/dyadasl/kinematics.csv")
    a = ap.parse_args(argv)
    base = os.path.dirname(os.path.abspath(a.streams))
    index = {}
    for r in csv.DictReader(open(a.streams, encoding="utf-8")):
        index[r["id"]] = {k: (os.path.join(base, v) if k in PATH_COLUMNS and v else v) for k, v in r.items()}
    units = list(csv.DictReader(open(a.units, encoding="utf-8")))
    t0, rows, missing = time.time(), [], 0
    for k, u in enumerate(units):
        if u["id"] not in index:
            missing += 1
        else:
            n_words = len(u.get("text", "").split())
            kin = kinematics(read_body(index[u["id"]]), float(u["end"]) - float(u["start"]), n_words)
            rows.append(dict(id=u["id"], video=u["video"], split=u.get("split", ""), words=n_words,
                             **{f: round(kin[f], 6) for f in FIELDS[4:]}))
        if (k + 1) % 500 == 0 or k + 1 == len(units):
            el = time.time() - t0
            print(f"[{k + 1}/{len(units)}] {el:.0f} s so far, about {el / (k + 1) * (len(units) - k - 1):.0f} s left",
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    low = sum(r["valid_frac"] < 0.5 for r in rows)
    print(f"{len(rows)} units -> {a.out}; {missing} without a stream file; {low} with wrists found in < 50% of frames")


if __name__ == "__main__":
    sys.exit(main())
