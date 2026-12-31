"""Retrieval check before any training (user 2026-12-21): if we RETRIEVE older turns instead of compressing them, do
the picked turns hold what the target needs? No model, no GPU: frozen SHuBERT features (the stored all-layer
extraction, features.csv) give one key per older turn, the current clip gives the query, and cosine similarity picks
the top k older turns. The English is used ONLY to judge the picks (it never chooses them).

For every target with older turns (history beyond the `raw` nearest ones, which stay in the active memory anyway):
  hit       a picked older turn holds a content word of the target that the raw nearest turns do not hold
            (the same rule as the far-repeat subset in data/older_memory.py)
  rare hit  the same, counting only RARE words: words found in at most --rare_max units of that conversation
            (names, specific signs; common words such as "think" do not count) (user 2026-12-21)
  possible  targets where at least one older turn is a hit (only there can any method hit)
Methods (k picks each):
  retrieve-turn     cosine between the mean feature of the clip and of each older turn
  retrieve-window   best cosine between 2-second windows of the clip and of each older turn (a repeated sign is short)
  *-signer          the same after subtracting each signer's mean feature (removes "who signs" from the similarity).
                    --centring history (default, = the trained model, model/memory.py retrieve_picks): per role (self /
                    partner), the mean over the TARGET'S OWN EARLIER TURNS only (every history entry, nearest included;
                    each unit counts once with its frame mean); the clip loses the self mean, each older turn its own
                    role's mean. Nothing after the target is used. --centring split (the 2026-12-21 check): each
                    person's mean over all their units in the split, later turns and other conversations included.
  recency           the k older turns closest in time
  random            exact expectation over all k-subsets of the older turns
Also: how often a pick is the target's own signer (self) vs the share of self turns among the older turns.
Intervals: 95% bootstrap over conversations (videos), 1,000 draws, seed 0; also the differences between methods.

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

METHODS = ["retrieve-turn", "retrieve-window", "retrieve-turn-signer", "retrieve-window-signer"]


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


def signer_means(feats, signer_of):
    """unit id -> frames, unit id -> signer  ->  signer -> mean feature (mean over that signer's units)."""
    sums, counts = defaultdict(lambda: 0), defaultdict(int)
    for u, x in feats.items():
        s = (signer_of or {}).get(u)
        if s is not None:
            sums[s] = sums[s] + x.mean(0)
            counts[s] += 1
    return {s: sums[s] / counts[s] for s in counts}


def usable_older(item, feats, raw):
    """Older entries (beyond the raw nearest ones) whose units all have features, nearest first."""
    return [h for h in item.get("history", [])[raw:] if h["units"] and all(u in feats for u in h["units"])]


def history_role_means(item, feats):
    """role ('self' / 'partner') -> mean feature over the target's own earlier turns of that role (every history
    entry, nearest included; the mean of the units' frame means), as model/memory.py retrieve_picks. Units without
    features are skipped there too."""
    us = defaultdict(list)
    for h in item.get("history", []):
        us[h.get("rel")] += [feats[u].mean(0) for u in h["units"] if u in feats]
    return {r: np.mean(v, axis=0) for r, v in us.items() if v}


def pick(item, older, feats, smean, method, k, window, centring="history"):
    """Indices (into older) of the k older turns most similar to the target clip under `method`. centring 'history':
    role means from the target's own earlier turns (the trained model); 'split': smean, each person's mean over the
    split."""
    norm = method.endswith("-signer")
    by_turn = method.startswith("retrieve-turn")
    q = np.concatenate([feats[p] for p in item["parts"]])
    xs = [np.concatenate([feats[u] for u in h["units"]]) for h in older]
    if norm and centring == "history":
        rm = history_role_means(item, feats)
        q = q - rm["self"] if "self" in rm else q                      # the clip is the target's own signer
        xs = [x - rm[h.get("rel")] if h.get("rel") in rm else x for x, h in zip(xs, older)]
    elif norm and centring == "split":
        q = q - smean[item.get("signer")] if item.get("signer") in smean else q
        xs = [x - smean[h.get("signer")] if h.get("signer") in smean else x for x, h in zip(xs, older)]
    elif norm:
        raise ValueError(f"centring must be 'history' or 'split', not {centring!r}")
    if by_turn:
        qm = unit_norm(q.mean(0))
        s = [float(qm @ unit_norm(x.mean(0))) for x in xs]
    else:
        qw = unit_norm(windows(q, window))
        s = [float((qw @ unit_norm(windows(x, window)).T).max()) for x in xs]
    return sorted(range(len(older)), key=lambda j: -s[j])[:k]


def video_word_counts(rows):
    """units-csv rows -> {video: {word: number of units of that video whose English holds it}}"""
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for w in content_words(r.get("text", "")):
            out[r["video"]][w] += 1
    return out


def rare_words_of(word_counts, video, rare_max):
    return {w for w, c in word_counts.get(video, {}).items() if c <= rare_max}


def hit_lists(item, older, texts, raw, rare_words=None):
    """-> two lists over the older entries: does the entry hold a needed word / a needed RARE word. Needed = a content
    word of the target that none of the raw nearest turns holds."""
    near = set().union(set(), *[content_words(texts.get(u, "")) for h in item["history"][:raw] for u in h["units"]])
    need = content_words(item["text"]) - near
    need_rare = need & rare_words if rare_words is not None else set()
    words = [set().union(*[content_words(texts.get(u, "")) for u in h["units"]]) for h in older]
    return [bool(need & w) for w in words], [bool(need_rare & w) for w in words]


def bootstrap(per_video, names, reps=1000, seed=0):
    """per_video: video -> list of per-target dicts {method: hit value}. -> {method: [low, high]} of the mean over
    targets and {'a-b': [mean, low, high]} for method differences, resampling whole conversations."""
    vids = sorted(per_video)
    if not vids:
        return {}, {}
    rng = np.random.default_rng(seed)
    arr = {v: np.array([[t[m] for m in names] for t in per_video[v]]) for v in vids}
    draws = []
    for _ in range(reps):
        pick_v = rng.integers(0, len(vids), len(vids))
        rows = np.concatenate([arr[vids[i]] for i in pick_v])
        draws.append(rows.mean(0))
    draws = np.array(draws)
    ci = {m: [float(np.percentile(draws[:, j], 2.5)), float(np.percentile(draws[:, j], 97.5))]
          for j, m in enumerate(names)}
    full = np.concatenate([arr[v] for v in vids]).mean(0)
    main = names.index("retrieve-window-signer")
    diff = {}
    for j, m in enumerate(names):
        if j != main:
            d = draws[:, main] - draws[:, j]
            diff[f"retrieve-window-signer - {m}"] = [float(full[main] - full[j]), float(np.percentile(d, 2.5)),
                                                     float(np.percentile(d, 97.5))]
    return ci, diff


def check(items, texts, feats, raw=2, k=2, window=60, signer_of=None, word_counts=None, rare_max=3, progress=True,
          centring="history"):
    """items: list items (id, video, signer, text, parts, history nearest first). texts: unit id -> English.
    feats: unit id -> (T, d) frames. signer_of: unit id -> signer. word_counts: video_word_counts() for rare hits."""
    smean = signer_means(feats, signer_of) if centring == "split" else {}
    tot = {kind: {m: 0.0 for m in METHODS + ["recency", "random"]} for kind in ("any", "rare")}
    per_video = {"any": defaultdict(list), "rare": defaultdict(list)}
    possible = {"any": 0, "rare": 0}
    self_pick = {m: [0, 0] for m in METHODS}
    self_base, n_older = [0, 0], 0
    t0 = time.time()
    for i, it in enumerate(items):
        older = usable_older(it, feats, raw)
        if not older or not all(p in feats for p in it["parts"]):
            continue
        n_older += 1
        rare = rare_words_of(word_counts, it["video"], rare_max) if word_counts is not None else None
        h_any, h_rare = hit_lists(it, older, texts, raw, rare)
        if not any(h_any):
            continue
        picks = {m: pick(it, older, feats, smean, m, k, window, centring) for m in METHODS}
        for kind, h in (("any", h_any), ("rare", h_rare)):
            if not any(h):
                continue
            possible[kind] += 1
            row = {m: float(any(h[j] for j in top)) for m, top in picks.items()}
            row["recency"] = float(any(h[:k]))
            row["random"] = random_hit(len(older), sum(h), k)
            for m, v in row.items():
                tot[kind][m] += v
            per_video[kind][it.get("video")].append(row)
        for m, top in picks.items():
            self_pick[m][0] += sum(older[j].get("rel") == "self" for j in top)
            self_pick[m][1] += len(top)
        self_base[0] += sum(h.get("rel") == "self" for h in older)
        self_base[1] += len(older)
        if progress and (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(items)} targets, {el / 60:.1f} min, ~{el / (i + 1) * (len(items) - i - 1) / 60:.1f} min left",
                  flush=True)
    names = METHODS + ["recency", "random"]
    ci_any, diff_any = bootstrap(per_video["any"], names)
    out = dict(targets=len(items), with_older=n_older, possible=possible["any"], k=k, raw=raw, window_frames=window,
               centring=centring, conversations=len(per_video["any"]),
               hit_rate={m: v / max(possible["any"], 1) for m, v in tot["any"].items()},
               hit_rate_ci=ci_any, differences=diff_any,
               self_share_of_picks={m: v[0] / max(v[1], 1) for m, v in self_pick.items()},
               self_share_of_older_turns=self_base[0] / max(self_base[1], 1))
    if word_counts is not None:
        ci_rare, diff_rare = bootstrap(per_video["rare"], names)
        out["rare"] = dict(rare_max=rare_max, possible=possible["rare"],
                           hit_rate={m: v / max(possible["rare"], 1) for m, v in tot["rare"].items()},
                           hit_rate_ci=ci_rare, differences=diff_rare)
    return out


def load_inputs(data_config, split, features, layer):
    """-> data config, items, texts, signer_of, units rows, feats (frozen SHuBERT frames of the split's targets and
    memory units)."""
    d = yaml.safe_load(open(data_config))["data"]
    items = [json.loads(l) for l in open(d[split], encoding="utf-8") if l.strip()]
    for r in items:
        r.setdefault("parts", [r["id"]])
    rows = list(csv.DictReader(open(d["units"], encoding="utf-8")))
    texts = {r["id"]: r.get("text", "") for r in rows}
    signer_of = {r["id"]: r.get("signer") for r in rows}
    index = read_index(features)
    need = {p for r in items for p in r["parts"]} | {u for r in items for h in r.get("history", []) for u in h["units"]}
    need = sorted(u for u in need if u in index)
    print(f"{split}: {len(items)} targets; loading {len(need)} units' SHuBERT features "
          f"({'mean of all layers' if layer is None else f'layer {layer}'})", flush=True)
    t0, feats = time.time(), {}
    for j, u in enumerate(need):
        feats[u] = unit_frames(index[u]["file"], layer)
        if (j + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  loaded {j + 1}/{len(need)}, {el / 60:.1f} min, ~{el / (j + 1) * (len(need) - j - 1) / 60:.1f} min left",
                  flush=True)
    return d, items, texts, signer_of, rows, feats


def print_table(res):
    """Short table: hit rate [95% CI] per method, any and rare words, + own-signer share of the picks."""
    print(f"\n{res.get('split')}: centring {res['centring']}, k {res['k']}, window {res['window_frames']} frames, "
          f"{res['conversations']} conversations")
    for kind, r in (("any", res), ("rare", res.get("rare"))):
        if not r:
            continue
        print(f"\n{kind} words: {r['possible']} targets where a hit is possible")
        for m, v in r["hit_rate"].items():
            lo, hi = r["hit_rate_ci"].get(m, [float("nan")] * 2)
            own = res["self_share_of_picks"].get(m)
            print(f"  {m:24s} {v:.3f} [{lo:.3f}, {hi:.3f}]" + (f"   own signer {own:.2f}" if own is not None else ""))
        for name, (dm, lo, hi) in r["differences"].items():
            print(f"  {name:45s} {dm:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"\nown-signer share of all older turns: {res['self_share_of_older_turns']:.2f}", flush=True)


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
    ap.add_argument("--rare_max", type=int, default=3, help="rare word = in at most this many units of the conversation")
    ap.add_argument("--centring", default="history", choices=["history", "split"],
                    help="signer mean for the *-signer methods: 'history' = per role over the target's earlier turns "
                         "only, as the trained model (default); 'split' = per person over the whole split (12-21 check)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d, items, texts, signer_of, rows, feats = load_inputs(a.data_config, a.split, a.features, a.layer)
    res = check(items, texts, feats, raw=a.raw, k=a.k, window=a.window, signer_of=signer_of,
                word_counts=video_word_counts(rows), rare_max=a.rare_max, centring=a.centring)
    res.update(split=a.split, layer=a.layer)
    print(json.dumps(res, indent=1))
    print_table(res)
    out = a.out or os.path.join(os.path.dirname(d["units"]), f"retrieval_check_{a.split}_{a.centring}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
