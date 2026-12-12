"""Re-extract SHuBERT features with the SHuBERT fine-tuned in stage 1 (decision 2026-12-11).

After YouTube-ASL training (video_mode streams), SHuBERT is frozen and the OpenASL and dyadic features are computed
again with it, from the same per-stream inputs (face, hands, body). Uses our streams encoder (model/encoder.py), which
a test shows gives exactly the official extraction's layers.

  --ckpt      a stage-1 run (runs/X/best or its model.pt): SHuBERT weights are taken from it
              (or --official CKPT: an original SHuBERT checkpoint, to reproduce the first extraction)
  --streams   streams.csv (features/index_features.py --kind streams)
  --out       folder: OUT/shubert_feats/ID.npy (12, T, 768; float16 with --fp16) + OUT/features.csv
Resumes (skips units already written); progress every 30 s.

Usage
  python features/reextract_shubert.py --ckpt runs/stage1_ytasl/best --streams data-bin/openasl/shubert/streams.csv \
      --out data-bin/openasl/shubert_ft
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model.data import read_index  # noqa: E402
from model.encoder import SHuBERTStreams, load_shubert  # noqa: E402

PREFIX = "video.streams.shubert."


def shubert_from_run(repo, ckpt):
    path = os.path.join(ckpt, "model.pt") if os.path.isdir(ckpt) else ckpt
    state = torch.load(path, map_location="cpu", weights_only=False)["state"]
    sd = {k[len(PREFIX):]: v for k, v in state.items() if k.startswith(PREFIX)}
    if not sd:
        raise SystemExit(f"{path} has no SHuBERT weights (was it trained with video_mode: streams?)")
    m = load_shubert(repo)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if unexpected:
        raise SystemExit(f"unexpected SHuBERT keys, e.g. {unexpected[:3]}")
    return m, len(sd), len(missing)


def load_streams(f):
    arr = [np.load(f["face"]), np.load(f["hand1"]), np.load(f["hand2"]), np.load(f["body"])]
    T = min(len(x) for x in arr)
    return [torch.from_numpy(x[:T].reshape(T, -1).astype(np.float32)) for x in arr]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt")
    g.add_argument("--official")
    ap.add_argument("--streams", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default="third_party/SHuBERT")
    ap.add_argument("--fp16", action="store_true", help="store float16 (half the disk)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.ckpt:
        sh, n, miss = shubert_from_run(a.repo, a.ckpt)
        print(f"SHuBERT from {a.ckpt}: {n} tensors loaded, {miss} left at their initial values")
    else:
        sh = load_shubert(a.repo, a.official)
    enc = SHuBERTStreams(sh).to(a.device).eval()
    index = read_index(a.streams)
    os.makedirs(os.path.join(a.out, "shubert_feats"), exist_ok=True)
    todo = [i for i in index if not os.path.exists(os.path.join(a.out, "shubert_feats", f"{i}.npy"))]
    print(f"{len(index)} units, {len(index) - len(todo)} already done", flush=True)
    t0 = last = time.time()
    for n, i in enumerate(todo, 1):
        face, lh, rh, body = [x.unsqueeze(0).to(a.device) for x in load_streams(index[i])]
        with torch.no_grad():
            y = enc(face, lh, rh, body, torch.ones(1, face.shape[1], dtype=torch.bool, device=a.device))[0]
        y = y.cpu().numpy()
        np.save(os.path.join(a.out, "shubert_feats", f"{i}.npy"), y.astype(np.float16 if a.fp16 else np.float32))
        if time.time() - last > 30 or n == len(todo):
            last = time.time()
            el = last - t0
            print(f"[{n}/{len(todo)}] {el / 60:.1f} min so far, about {el / n * (len(todo) - n) / 60:.0f} min left",
                  flush=True)
    with open(os.path.join(a.out, "features.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "frames", "file"])
        for i in index:
            p = os.path.join(a.out, "shubert_feats", f"{i}.npy")
            if os.path.exists(p):
                w.writerow([i, np.load(p, mmap_mode="r").shape[1], f"shubert_feats/{i}.npy"])
    print(f"done -> {a.out}/features.csv")


if __name__ == "__main__":
    sys.exit(main())
