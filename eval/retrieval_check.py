"""Retrieval check before any training (user 2026-12-21): if we RETRIEVE older turns instead of compressing them, do
the picked turns hold what the target needs? No model, no GPU: frozen SHuBERT features (the stored all-layer
extraction, features.csv) give one key per older turn, the current clip gives the query, and cosine similarity picks
the top k older turns. The English is used ONLY to judge the picks (it never chooses them).

For every target with older turns (history beyond the `raw` nearest ones, which stay in the active memory anyway):
  hit       a picked older turn holds a content word of the target that the raw nearest turns do not hold
            (the same rule as the far-repeat subset in data/older_memory.py)
  possible  targets where at least one older turn is a hit (only there can any method hit)
Methods (k picks each):
  retrieve-turn     cosine between the mean feature of the clip and of each older turn
  retrieve-window   best cosine between 2-second windows of the clip and of each older turn (a repeated sign is short)
  *-signer          the same after subtracting each signer's mean feature (removes "who signs" from the similarity)
  recency           the k older turns closest in time
  random            exact expectation over all k-subsets of the older turns
Also: how often a pick is the target's own signer (self) vs the share of self turns among the older turns.

    python eval/retrieval_check.py --split valid
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data.older_memory import content_words  # noqa: E402
from model.data import read_index  # noqa: E402


def unit_frames(path, layer):
    """(12, T, 768) all-layer SHuBERT file -> (T, 768) float32: one layer, or the mean of all layers (layer None)."""
    a = np.load(path, mmap_mode="r")
    x = a.mean(0) if layer is None else a[layer]
    return np.asarray(x, dtype=np.float32)


def windows(x, w):
    """(T, d) -> (n, d) means of consecutive non-overlapping windows of w frames (a shorter clip: one window)."""
    n = max(1, len(x) // w)
    return np.stack([x[i * w:(i + 1) * w].mean(0) if i < n - 1 else x[i * w:].mean(0) for i in range(n)])


def unit_norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def random_hit(n, h, k):
    """Chance that k picks drawn without replacement from n older turns, h of them hits, contain at least one hit."""
    k = min(k, n)
    if h == 0:
        return 0.0
    if n - h < k:
        return 1.0
    return 1.0 - math.comb(n - h, k) / math.comb(n, k)


def score_turns(q_mean, q_win, keys, method):
    """-> one similarity per older turn. keys: list of (mean (d,), windows (n, d)), already normalised."""
    if method == "turn":
        return [float(q_mean @ m) for m, _ in keys]
    return [float((q_win @ w.T).max()) for _, w in keys]


def check(items, texts, feats, raw=2, k=2, window=60, signer_of=None, progress=True):
    """items: list items (id, video, signer, text, parts, history nearest first). texts: unit id -> English.
    feats: unit id -> (T, d) frames. signer_of: unit id -> signer (for the per-signer mean). -> summary dict."""
    # per-signer mean feature over every unit we can see (targets and memory units)
    sums, counts = defaultdict(lambda: 0), defaultdict(int)
    for u, x in feats.items():
        s = (signer_of or {}).get(u)
        if s is not None:
            sums[s] = sums[s] + x.mean(0)
            counts[s] += 1
    smean = {s: sums[s] / counts[s] for s in counts}
    methods = ["retrieve-turn", "retrieve-window", "retrieve-turn-signer", "retrieve-window-signer", "recency", "random"]
    tot = {m: 0.0 for m in methods}
    self_pick = {m: [0, 0] for m in methods if m.startswith("retrieve")}
    self_base, n_older, n_possible = [0, 0], 0, 0
    t0 = time.time()
    for i, it in enumerate(items):
        hist = it.get("history", [])
        older = [h for h in hist[raw:] if all(u in feats for u in h["units"]) and h["units"]]
        if not older or not all(p in feats for p in it["parts"]):
            continue
        n_older += 1
        near = set().union(set(), *[content_words(texts.get(u, "")) for h in hist[:raw] for u in h["units"]])
        need = content_words(it["text"]) - near
        hit = [bool(need & set().union(*[content_words(texts.get(u, "")) for u in h["units"]])) for h in older]
        if not any(hit):
            continue
        n_possible += 1
        q = np.concatenate([feats[p] for p in it["parts"]])
        ks = [np.concatenate([feats[u] for u in h["units"]]) for h in older]
        sig = it.get("signer")
        for norm in (False, True):
            def prep(x, s):
                return x - smean[s] if norm and s in smean else x
            qx = prep(q, sig)
            qm, qw = unit_norm(qx.mean(0)), unit_norm(windows(qx, window))
            keys = [(unit_norm(prep(x, h.get("signer")).mean(0)), unit_norm(windows(prep(x, h.get("signer")), window)))
                    for x, h in zip(ks, older)]
            for kind in ("turn", "window"):
                m = f"retrieve-{kind}" + ("-signer" if norm else "")
                s = score_turns(qm, qw, keys, kind)
                top = sorted(range(len(older)), key=lambda j: -s[j])[:k]
                tot[m] += any(hit[j] for j in top)
                self_pick[m][0] += sum(older[j].get("rel") == "self" for j in top)
                self_pick[m][1] += len(top)
        tot["recency"] += any(hit[:k])
        tot["random"] += random_hit(len(older), sum(hit), k)
        self_base[0] += sum(h.get("rel") == "self" for h in older)
        self_base[1] += len(older)
        if progress and (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(items)} targets, {el / 60:.1f} min, ~{el / (i + 1) * (len(items) - i - 1) / 60:.1f} min left",
                  flush=True)
    out = dict(targets=len(items), with_older=n_older, possible=n_possible, k=k, raw=raw, window_frames=window,
               hit_rate={m: tot[m] / max(n_possible, 1) for m in methods},
               self_share_of_picks={m: v[0] / max(v[1], 1) for m, v in self_pick.items()},
               self_share_of_older_turns=self_base[0] / max(self_base[1], 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_config", default="configs/data_dyadic.yaml")
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    ap.add_argument("--features", default="data-bin/dyadasl/shubert/features.csv",
                    help="stored all-layer SHuBERT files (12, T, 768) per unit")
    ap.add_argument("--layer", type=int, default=None, help="one SHuBERT layer (0-11); default: mean of all layers")
    ap.add_argument("--raw", type=int, default=2, help="nearest turns kept raw in the active memory (not retrieved)")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--window", type=int, default=60, help="window length in frames (60 = 2 s at 30 fps)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = yaml.safe_load(open(a.data_config))["data"]
    items = [json.loads(l) for l in open(d[a.split], encoding="utf-8") if l.strip()]
    for r in items:
        r.setdefault("parts", [r["id"]])
    rows = list(csv.DictReader(open(d["units"], encoding="utf-8")))
    texts = {r["id"]: r.get("text", "") for r in rows}
    signer_of = {r["id"]: r.get("signer") for r in rows}
    index = read_index(a.features)
    need = {p for r in items for p in r["parts"]} | {u for r in items for h in r.get("history", []) for u in h["units"]}
    need = sorted(u for u in need if u in index)
    print(f"{a.split}: {len(items)} targets; loading {len(need)} units' SHuBERT features "
          f"({'mean of all layers' if a.layer is None else f'layer {a.layer}'})", flush=True)
    t0, feats = time.time(), {}
    for j, u in enumerate(need):
        feats[u] = unit_frames(index[u]["file"], a.layer)
        if (j + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  loaded {j + 1}/{len(need)}, {el / 60:.1f} min, ~{el / (j + 1) * (len(need) - j - 1) / 60:.1f} min left",
                  flush=True)
    res = check(items, texts, feats, raw=a.raw, k=a.k, window=a.window, signer_of=signer_of)
    res.update(split=a.split, layer=a.layer)
    print(json.dumps(res, indent=1))
    out = a.out or os.path.join(os.path.dirname(d["units"]), f"retrieval_check_{a.split}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
