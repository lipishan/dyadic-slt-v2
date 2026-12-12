"""Compress each unit's SHuBERT features once, for the memory (decisions 2026-12-11/12, he2024malmm).

Each unit (12 layers, frames, 768) -> K pieces (12, K, 768): repeatedly merge the two NEIGHBOURING groups of frames
that are most alike (cosine similarity of their mean, on the average of the 12 layers) until K groups remain.
Temporal order is kept; a piece is the mean of its frames over every layer; piece sizes are kept. Units with
fewer than K frames keep all frames. No learned parts, so it is done once before training.

Output per unit: OUT/ID.npz with pieces (12, K', 768) float16, counts (K',) frames per piece, starts (K',) first
frame of each piece. Plus OUT/index.csv (id, frames, pieces). Resumes: units already done are skipped.

Usage:
  python features/compress_memory.py                      # K=16, default folders
  python features/compress_memory.py --k 8 --out data-bin/dyadasl/memory_k8
"""
import argparse
import csv
import heapq
import os
import sys
import time

import numpy as np


def merge_groups(x, k):
    """x: (T, D) per-frame features. -> list of (start, end) frame ranges, in order, len = min(k, T).
    Greedy: always merge the most similar pair of neighbouring groups (cosine of group means)."""
    T = len(x)
    if T <= k:
        return [(i, i + 1) for i in range(T)]
    x = x.astype(np.float64)
    sums, counts = x.copy(), np.ones(T)
    nxt, prv = list(range(1, T + 1)), list(range(-1, T - 1))
    end = list(range(1, T + 1))
    alive, version = [True] * T, [0] * T

    def sim(i, j):
        a, b = sums[i] / counts[i], sums[j] / counts[j]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 1.0

    heap = [(-sim(i, i + 1), i, i + 1, 0, 0) for i in range(T - 1)]
    heapq.heapify(heap)
    groups = T
    while groups > k:
        s, i, j, vi, vj = heapq.heappop(heap)
        if not (alive[i] and alive[j]) or version[i] != vi or version[j] != vj or nxt[i] != j:
            continue
        sums[i] += sums[j]
        counts[i] += counts[j]
        end[i] = end[j]
        alive[j] = False
        nxt[i] = nxt[j]
        if nxt[j] < T:
            prv[nxt[j]] = i
        version[i] += 1
        groups -= 1
        if prv[i] >= 0:
            p = prv[i]
            heapq.heappush(heap, (-sim(p, i), p, i, version[p], version[i]))
        if nxt[i] < T:
            n = nxt[i]
            heapq.heappush(heap, (-sim(i, n), i, n, version[i], version[n]))
    out, i = [], 0
    while i < T:
        out.append((i, end[i]))
        i = end[i]
    return out


def compress(feats, k):
    """feats: (L, T, D) -> pieces (L, K', D) float16, counts (K',), starts (K',)."""
    groups = merge_groups(feats.mean(0), k)
    pieces = np.stack([feats[:, s:e].mean(1) for s, e in groups], axis=1).astype(np.float16)
    return pieces, np.array([e - s for s, e in groups], dtype=np.int32), np.array([s for s, _ in groups], dtype=np.int32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data-bin/dyadasl/shubert/features.csv",
                    help="id, frames, file (relative to the csv's folder), from features/shubert_extract.py")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--out", help="default: data-bin/dyadasl/memory_k<K>")
    a = ap.parse_args()
    out = a.out or f"data-bin/dyadasl/memory_k{a.k}"
    os.makedirs(out, exist_ok=True)
    base = os.path.dirname(os.path.abspath(a.features))
    rows = list(csv.DictReader(open(a.features, encoding="utf-8")))
    todo = [r for r in rows if not os.path.exists(os.path.join(out, f"{r['id']}.npz"))]
    print(f"{len(rows)} units, {len(rows) - len(todo)} already done, K={a.k}", flush=True)
    t0 = time.time()
    for n, r in enumerate(todo, 1):
        f = np.load(os.path.join(base, r["file"]))
        pieces, counts, starts = compress(f, a.k)
        np.savez(os.path.join(out, f"{r['id']}.npz"), pieces=pieces, counts=counts, starts=starts)
        if n % 100 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"[{n}/{len(todo)}] {el / 60:.1f} min so far, about {el / n * (len(todo) - n) / 60:.0f} min left",
                  flush=True)
    with open(os.path.join(out, "index.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "frames", "pieces"])
        for r in rows:
            p = os.path.join(out, f"{r['id']}.npz")
            if os.path.exists(p):
                w.writerow([r["id"], r["frames"], len(np.load(p)["counts"])])
    print(f"Wrote {out}/ (+ index.csv)")


if __name__ == "__main__":
    sys.exit(main())
