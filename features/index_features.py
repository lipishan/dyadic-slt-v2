"""Index feature files for the loader (model/data.py).

  --kind shubert  DIR/shubert_feats/ID.npy (12, T, 768)                      -> DIR/features.csv (id, frames, file)
  --kind streams  DIR/face_feats/ID_face.npy, DIR/hand_feats/ID_hand1.npy, ID_hand2.npy, DIR/body_feats/ID_pose.npy
                  (SHuBERT's own layout; features/shubert_extract.py writes it too)
                                                                             -> DIR/streams.csv (id, frames, face,
                                                                                hand1, hand2, body)
Other layouts: --face/--hand1/--hand2/--body/--shubert patterns with {id}, relative to DIR.
Only file headers are read (memory-mapped), so it is fast. Units with a missing stream are listed and skipped.

Usage
  python features/index_features.py --dir data-bin/dyadasl/shubert --kind streams
  python features/index_features.py --dir /data/ytasl/shubert --kind streams --face "face/{id}.npy" ...
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

PATTERNS = dict(shubert="shubert_feats/{id}.npy", face="face_feats/{id}_face.npy", hand1="hand_feats/{id}_hand1.npy",
                hand2="hand_feats/{id}_hand2.npy", body="body_feats/{id}_pose.npy")


def ids_from(root, pattern):
    pre, post = pattern.split("{id}")
    files = glob.glob(os.path.join(root, pre + "*" + post))
    return sorted(os.path.basename(f)[len(os.path.basename(pre)):len(os.path.basename(f)) - len(post)] for f in files)


def frames(path, axis):
    return np.load(path, mmap_mode="r").shape[axis]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--kind", choices=["shubert", "streams"], required=True)
    for k, v in PATTERNS.items():
        ap.add_argument(f"--{k}", default=v)
    ap.add_argument("--out", help="default DIR/features.csv or DIR/streams.csv")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.kind == "shubert":
        cols, key = ["file"], {"file": a.shubert}
    else:
        cols, key = ["face", "hand1", "hand2", "body"], {"face": a.face, "hand1": a.hand1, "hand2": a.hand2,
                                                       "body": a.body}
    ids = ids_from(a.dir, key[cols[0]])
    out = a.out or os.path.join(a.dir, "features.csv" if a.kind == "shubert" else "streams.csv")
    rows, missing = [], []
    for n, i in enumerate(ids, 1):
        rel = {c: key[c].format(id=i) for c in cols}
        if not all(os.path.exists(os.path.join(a.dir, p)) for p in rel.values()):
            missing.append(i)
            continue
        if a.kind == "shubert":
            T = frames(os.path.join(a.dir, rel["file"]), 1)
        else:
            T = min(frames(os.path.join(a.dir, p), 0) for p in rel.values())
        rows.append(dict(id=i, frames=T, **rel))
        if n % 5000 == 0 or n == len(ids):
            el = time.time() - t0
            print(f"[{n}/{len(ids)}] {el:.0f} s so far, about {el / n * (len(ids) - n):.0f} s left", flush=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "frames"] + cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} units -> {out}" + (f"; {len(missing)} with a missing stream, e.g. {missing[:3]}" if missing else ""))


if __name__ == "__main__":
    sys.exit(main())
