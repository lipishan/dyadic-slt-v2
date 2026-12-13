"""Index feature files for the loader (model/data.py).

  --kind shubert  DIR/shubert_feats/ID.npy (12, T, 768)                      -> DIR/features.csv (id, frames, file)
  --kind streams  DIR/face_feats/ID_face.npy, DIR/hand_feats/ID_hand1.npy, ID_hand2.npy, DIR/body_feats/ID_pose.npy
                  (SHuBERT's own layout; features/shubert_extract.py writes it too)
                                                                             -> DIR/streams.csv (id, frames, face,
                                                                                hand1, hand2, body)
  --kind npz      one .npz per clip anywhere under DIR (keys face, left_hand, right_hand, body_posture; e.g. our
                  YouTube-ASL / OpenASL extraction)                          -> DIR/streams.csv (id, frames, npz,
                                                                                crop_ok); id = file name without .npz
                  frames are read from the file header (no data loaded); crop_ok = the file's signer_crop_ok (recorded
                  and counted, nothing is dropped)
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
import zipfile

import numpy as np

PATTERNS = dict(shubert="shubert_feats/{id}.npy", face="face_feats/{id}_face.npy", hand1="hand_feats/{id}_hand1.npy",
                hand2="hand_feats/{id}_hand2.npy", body="body_feats/{id}_pose.npy")


def ids_from(root, pattern):
    pre, post = pattern.split("{id}")
    files = glob.glob(os.path.join(root, pre + "*" + post))
    return sorted(os.path.basename(f)[len(os.path.basename(pre)):len(os.path.basename(f)) - len(post)] for f in files)


def frames(path, axis):
    return np.load(path, mmap_mode="r").shape[axis]


def npz_info(path):
    """-> (frames of the face stream, signer_crop_ok or ''), reading only headers / one tiny key"""
    with zipfile.ZipFile(path) as zf:
        with zf.open("face.npy") as f:
            version = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape = read(f)[0]
        names = zf.namelist()
    ok = ""
    if "signer_crop_ok.npy" in names:
        with np.load(path) as z:
            ok = str(bool(z["signer_crop_ok"]))
    return shape[0], ok


def index_npz(root, out):
    files = sorted(glob.glob(os.path.join(root, "**", "*.npz"), recursive=True),
                   key=lambda f: os.path.splitext(os.path.basename(f))[0])
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    dup = sorted({a for a, b in zip(ids, ids[1:]) if a == b})          # sorted by id: duplicates are neighbours
    if dup:
        raise SystemExit(f"{len(dup)} clip ids appear in two folders, e.g. {dup[:3]}: ids must be unique")
    t0, rows, bad = time.time(), [], 0
    for n, (i, f) in enumerate(zip(ids, files), 1):
        T, ok = npz_info(f)
        bad += ok == "False"
        rows.append(dict(id=i, frames=T, npz=os.path.relpath(f, os.path.dirname(os.path.abspath(out))), crop_ok=ok))
        if n % 5000 == 0 or n == len(files):
            el = time.time() - t0
            print(f"[{n}/{len(files)}] {el:.0f} s so far, about {el / n * (len(files) - n):.0f} s left", flush=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "frames", "npz", "crop_ok"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips -> {out}; signer_crop_ok False: {bad}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--kind", choices=["shubert", "streams", "npz"], required=True)
    for k, v in PATTERNS.items():
        ap.add_argument(f"--{k}", default=v)
    ap.add_argument("--out", help="default DIR/features.csv or DIR/streams.csv")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.kind == "npz":
        return index_npz(a.dir, a.out or os.path.join(a.dir, "streams.csv"))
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
