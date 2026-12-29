"""Translation scores with conversation-level bootstrap CIs (decision 2026-12-12).

Metrics: BLEU-1..4 (SacreBLEU, corpus), chrF (corpus), ROUGE-L (mean sentence F1 x 100), BLEURT (BLEURT-20, mean),
NLL per reference token and NLL per reference WORD (forced decoding; targets with a likelihood only). Per token
depends on the tokenizer, so compare T5 and Qwen with NLL/word (same total NLL, divided by the words of the reference).
Resampling unit = conversation (video); seeds (several eval dirs per system) are averaged inside each resample.

  python eval/metrics.py --a runs/dyadic_mem_t5_s*/eval_test                  # one system: scores + 95% CIs
  python eval/metrics.py --a runs/dyadic_nomem_t5_s*/eval_test --b runs/dyadic_mem_t5_s*/eval_test   # paired b - a
  --hyp_col hyp     another translation column     --where "n_entries > 0"   pandas filter on units.csv
  --bleurt          compute BLEURT-20 (cached per eval dir in bleurt.csv; needs bleurt-pytorch, GPU recommended)
Writes the table to stdout and, with --json, to a file.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

CORPUS = {f"BLEU-{n}": BLEU(max_ngram_order=n) for n in (1, 2, 3, 4)}
CORPUS["chrF"] = CHRF()


def sentence_stats(metric, hyps, refs):
    return np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype=np.float64)


def corpus_score(metric, stats):
    return metric._compute_score_from_stats(stats.sum(0).tolist()).score


def rouge_l(hyps, refs):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return np.array([sc.score(r, h)["rougeL"].fmeasure * 100 for h, r in zip(hyps, refs)])


def bleurt_scores(eval_dir, ids, hyps, refs, hyp_col, batch=32, checkpoint="lucadiliello/BLEURT-20"):
    cache = os.path.join(eval_dir, f"bleurt_{hyp_col}.csv")
    if os.path.exists(cache):
        c = pd.read_csv(cache).set_index("id")["bleurt"]
        if set(ids) <= set(c.index):
            return c.loc[ids].to_numpy(float)
    import torch
    from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BleurtTokenizer.from_pretrained(checkpoint)
    model = BleurtForSequenceClassification.from_pretrained(checkpoint).to(dev).eval()
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(hyps), batch):
            t = tok(refs[i:i + batch], hyps[i:i + batch], padding="longest", truncation=True, max_length=512,
                    return_tensors="pt").to(dev)
            out += model(**t).logits.flatten().float().cpu().tolist()
            done, el = min(i + batch, len(hyps)), time.time() - t0
            print(f"  BLEURT ({dev}) [{done}/{len(hyps)}] {el / 60:.1f} min so far, about "
                  f"{el / done * (len(hyps) - done) / 60:.1f} min left", file=sys.stderr, flush=True)
    pd.DataFrame(dict(id=ids, bleurt=out)).to_csv(cache, index=False)
    return np.array(out)


def load_system(dirs, hyp_col, where, bleurt, tags=None):
    """-> list (seeds) of per-unit arrays, aligned on the ids of the first dir. With `tags` (tags.csv of
    data/make_tags.py), its 0/1 tag columns can be used in `where`, e.g. "answers_partner == 1"."""
    frames = [pd.read_csv(os.path.join(d, "units.csv"), keep_default_na=False) for d in dirs]
    base = frames[0]
    if tags:
        t = pd.read_csv(tags, keep_default_na=False)
        cols = [c for c in t.columns if c != "id" and c not in base.columns]
        t = t[["id"] + cols]
        for c in cols:
            t[c] = pd.to_numeric(t[c], errors="coerce").fillna(0).astype(int)
        base = base.merge(t, on="id", how="left")
        base[cols] = base[cols].fillna(0).astype(int)              # a target without tags has none of them
    if where:
        base = base.query(where)
    ids = base["id"].tolist()
    seeds = []
    for d, f in zip(dirs, frames):
        f = f.set_index("id").loc[ids]
        hyps = f[hyp_col].fillna("").astype(str).tolist()         # an empty translation is "", not the word "nan"
        refs = f["ref"].astype(str).tolist()
        s = {k: sentence_stats(m, hyps, refs) for k, m in CORPUS.items()}
        s["ROUGE-L"] = rouge_l(hyps, refs)
        if bleurt:
            s["BLEURT"] = bleurt_scores(d, ids, hyps, refs, hyp_col)
        lp = pd.to_numeric(f["logp"], errors="coerce").to_numpy(float)
        nt = pd.to_numeric(f["ntok"], errors="coerce").to_numpy(float)
        s["NLL"] = np.stack([np.nan_to_num(-lp), np.where(np.isnan(lp), 0, nt)], 1)
        nw = np.array([len(r.split()) for r in refs], dtype=float)
        s["NLL/word"] = np.stack([np.nan_to_num(-lp), np.where(np.isnan(lp), 0, nw)], 1)
        seeds.append(s)
    return ids, base["video"].to_numpy(), seeds


def value(metric, seeds, idx):
    vals = []
    for s in seeds:
        x = s[metric][idx]
        if metric in CORPUS:
            vals.append(corpus_score(CORPUS[metric], x))
        elif metric in ("NLL", "NLL/word"):
            vals.append(x[:, 0].sum() / max(x[:, 1].sum(), 1))
        else:
            vals.append(x.mean())
    return float(np.mean(vals))


def draws(videos, n, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(videos == v) for v in np.unique(videos)]
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, help="eval dirs of system A (seeds)")
    ap.add_argument("--b", nargs="+", help="eval dirs of system B (paired comparison b - a)")
    ap.add_argument("--hyp_col", default="hyp")
    ap.add_argument("--where", default=None, help='subset of targets, e.g. "answers_partner == 1" (with --tags)')
    ap.add_argument("--tags", default=None, help="tags.csv of data/make_tags.py, to use its tags in --where")
    ap.add_argument("--bleurt", action="store_true")
    ap.add_argument("--n", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ids, videos, A = load_system(a.a, a.hyp_col, a.where, a.bleurt, a.tags)
    metrics = list(CORPUS) + ["ROUGE-L"] + (["BLEURT"] if a.bleurt else []) + ["NLL", "NLL/word"]
    D = draws(videos, a.n)
    alli = np.arange(len(ids))
    res = dict(units=len(ids), conversations=int(len(np.unique(videos))), seeds_a=len(A), metrics={})
    print(f"{len(ids)} units, {res['conversations']} conversations, {len(A)} seed(s)"
          + (f" vs {len(a.b)} seed(s)" if a.b else ""))
    if a.b:
        ids_b, _, B = load_system(a.b, a.hyp_col, None, a.bleurt)
        pos = {u: i for i, u in enumerate(ids_b)}
        missing = [u for u in ids if u not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} units of A are missing in B, e.g. {missing[:3]}")
        order = np.array([pos[u] for u in ids])
        B = [{k: v[order] for k, v in s.items()} for s in B]
        print(f"{'metric':8s} {'A':>8s} {'B':>8s} {'B-A':>8s}  95% CI              P(B better)")
        for m in metrics:
            va, vb = value(m, A, alli), value(m, B, alli)
            diffs = np.array([value(m, B, i) - value(m, A, i) for i in D])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            better = np.mean(diffs < 0) if m.startswith("NLL") else np.mean(diffs > 0)
            res["metrics"][m] = dict(a=va, b=vb, diff=vb - va, lo=lo, hi=hi, p_b_better=better)
            print(f"{m:9s} {va:8.2f} {vb:8.2f} {vb - va:+8.2f}  [{lo:+.2f}, {hi:+.2f}]  {better:.3f}")
    else:
        print(f"{'metric':8s} {'score':>8s}  95% CI")
        for m in metrics:
            v = value(m, A, alli)
            lo, hi = np.percentile([value(m, A, i) for i in D], [2.5, 97.5])
            res["metrics"][m] = dict(score=v, lo=lo, hi=hi)
            print(f"{m:9s} {v:8.2f}  [{lo:.2f}, {hi:.2f}]")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
