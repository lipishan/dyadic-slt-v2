"""Does retrieval help translation? (user 2026-12-21) Evaluation only, no training: a trained memory run scores the
same targets with the same reference English, and only WHICH older turns sit in its memory changes:

  nearest       the `raw` nearest turns only (no older turn)
  recency       nearest + the k next older turns in time (what a raw-(raw+k) window gives)
  retrieved     nearest + the k older turns most similar to the clip (frozen SHuBERT features, eval/retrieval_check.py)
  random        nearest + k random older turns (seed fixed)

The chosen older turns are given in time order (nearest first) and take the distance markers of the recency turns
they replace, so every variant has the same number of entries and the same markers: only the content differs. The
self/partner marker stays the true one. Use a run that reads raw+k raw turns (e.g. abl_raw5: 5 raw turns), so the
older turns are read as raw frames.
Reported: NLL per token of each variant on (a) all scored targets with more than k older turns, (b) the targets where
some older turn holds a needed word, (c) the same for rare words (eval/retrieval_check.py); differences retrieved -
recency and retrieved - random (negative = retrieval is better) with 95% intervals from a bootstrap over conversations.
needed_words (option A, user 2026-12-21; also RQ2-A): the same comparison on ONLY the tokens of the needed words of
each target (content words the 2 nearest turns lack but some older turn holds; "rare": only words in <= rare_max units
of the conversation). The words are chosen once per target from the English, the same for every variant, so the ~40
other tokens of a turn (which memory cannot help) no longer dilute the difference.

    python eval/retrieval_eval.py --run runs/abl_raw5_s1 --split valid
Retrieval runs (entry_mode retrieve, e.g. the main model; user 2026-12-26, option A): the 4 variants as above (the run
keeps every turn it is given, since it gets exactly --k older turns), plus a 5th, own: all older turns with their true
markers, so the run picks its own 2 with its own SHuBERT, exactly as at test. own_minus_* = NLL(own) - NLL(other).
    python eval/retrieval_eval.py --run runs/dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen_s1 --split test
"""
import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval.analyses import lemma, words  # noqa: E402
from eval.evaluate import load_run, score_pass, token_offsets  # noqa: E402
from eval.metrics import draws  # noqa: E402
from eval.retrieval_check import (hit_lists, load_inputs, pick, rare_words_of, signer_means, usable_older,  # noqa: E402
                                  video_word_counts)
from data.older_memory import content_words  # noqa: E402
from model.build import data_cfg, make_dataset  # noqa: E402


def with_older(item, older, chosen, raw, k):
    """item whose history = its raw nearest entries + older[chosen] (time order, nearest first), the chosen entries
    taking the dist markers of older[:k] so all variants carry the same markers."""
    chosen = sorted(chosen)
    dists = [older[j].get("dist") for j in range(k)]
    picked = [dict(older[j], dist=d, same_turn=False) for j, d in zip(chosen, dists)]
    return dict(item, history=item["history"][:raw] + picked)


def variants(items, feats, smean, raw, k, method, window, seed=0, own=False):
    """-> {variant: [items]} on the targets with more than k usable older turns (the same targets in every variant).
    own (retrieval runs, user 2026-12-26 option A): a 5th variant with ALL its older turns and their TRUE markers, so
    the run makes its own picks exactly as at test (the 4 others keep the same markers for every variant)."""
    rng = random.Random(seed)
    out = {"nearest": [], "recency": [], "retrieved": [], "random": []}
    if own:
        out["own"] = []
    for it in items:
        older = usable_older(it, feats, raw)
        if len(older) <= k or not all(p in feats for p in it["parts"]):
            continue
        it = dict(it, history=it["history"][:raw] + older)          # only entries with features
        out["nearest"].append(dict(it, history=it["history"][:raw]))
        out["recency"].append(with_older(it, older, list(range(k)), raw, k))
        out["retrieved"].append(with_older(it, older, pick(it, older, feats, smean, method, k, window), raw, k))
        out["random"].append(with_older(it, older, rng.sample(range(len(older)), k), raw, k))
        if own:
            out["own"].append(it)                                    # the run's own retrieval, true markers
    return out


def needed_spans(item, older, texts, raw, rare_words=None):
    """-> (spans, rare spans): character spans in the target English of its needed words = content words that none of
    the raw nearest turns holds but some older turn does (rare: only words in rare_words)."""
    near = set().union(set(), *[content_words(texts.get(u, "")) for h in item["history"][:raw] for u in h["units"]])
    far = set().union(set(), *[content_words(texts.get(u, "")) for h in older for u in h["units"]])
    need = (content_words(item["text"]) - near) & far
    need_rare = need & rare_words if rare_words is not None else set()
    spans, rare = [], []
    for w, a, b, _ in words(item["text"]):
        key = lemma(w)
        if key in need:
            spans.append((a, b))
        if key in need_rare:
            rare.append((a, b))
    return spans, rare


def token_positions(offsets, spans):
    """Token k counts if its character span overlaps a word span (a word may take several tokens)."""
    return [k for k, (a, b) in enumerate(offsets) if b > a and any(a < e and b > s for s, e in spans)]


def token_scores(scores, positions):
    """per-target per-token log-probs + chosen positions -> {id: dict(logp, ntok)} over those positions only."""
    out = {}
    for u, pos in positions.items():
        lp = scores[u]["tok_lp"]
        if pos and max(pos) < len(lp):
            out[u] = dict(logp=float(sum(lp[k] for k in pos)), ntok=len(pos))
    return out


def nll(scores, ids):
    lp = sum(scores[u]["logp"] for u in ids)
    nt = sum(scores[u]["ntok"] for u in ids)
    return -lp / max(nt, 1)


def diff_ci(sa, sb, ids, videos, n=1000, seed=0):
    """NLL(a) - NLL(b) on ids, with a 95% bootstrap interval over conversations (paired: same targets)."""
    ids = list(ids)
    v = np.array([videos[u] for u in ids])
    la = np.array([sa[u]["logp"] for u in ids])
    lb = np.array([sb[u]["logp"] for u in ids])
    nt = np.array([sa[u]["ntok"] for u in ids])
    point = (-la.sum() + lb.sum()) / max(nt.sum(), 1)
    boot = [(-la[d].sum() + lb[d].sum()) / max(nt[d].sum(), 1) for d in draws(v, n, seed)] if len(ids) else [0.0]
    return dict(diff=float(point), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                targets=len(ids), conversations=int(len(set(v))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    ap.add_argument("--features", default="data-bin/dyadasl/shubert/features.csv",
                    help="stored all-layer SHuBERT files (frozen; used only to CHOOSE the older turns)")
    ap.add_argument("--raw", type=int, default=2)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--method", default="retrieve-window-signer",
                    choices=["retrieve-turn", "retrieve-window", "retrieve-turn-signer", "retrieve-window-signer"])
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--rare_max", type=int, default=3)
    ap.add_argument("--nll_max_seconds", type=float, default=60.0)
    ap.add_argument("--max_tokens", type=int, default=None, help="scoring batch budget (default: the run's)")
    ap.add_argument("--whole_turns", metavar="EVAL_DIR", default=None, help="only the segments of the turns scored in "
                    "the main table (eval_test of the main model)")
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv", help="with --whole_turns: the turns of the data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg, model = load_run(a.run, a.ckpt)
    mem = (cfg.get("model") or {}).get("memory") or {}
    if mem.get("entry_mode") == "hybrid" and mem.get("raw_turns", 2) < a.raw + a.k:
        print(f"note: this run reads {mem.get('raw_turns')} raw turns; with raw {a.raw} + k {a.k} some chosen turns go "
              f"through its compressor, not as raw frames", flush=True)
    d, items, texts, signer_of, rows, feats = load_inputs(os.path.join(a.run, "config.yaml"), a.split, a.features, None)
    index = make_dataset(cfg, None, items=[]).index                  # the run's own feature / stream index
    items = [r for r in items if all(p in index for p in r["parts"])
             and float(r["end"]) - float(r["start"]) <= a.nll_max_seconds]
    smean = signer_means(feats, signer_of)
    own = mem.get("entry_mode") == "retrieve"
    if own and (mem.get("raw_turns", 2) != a.raw or mem.get("retrieve_k", 2) < a.k):
        raise SystemExit(f"this retrieval run keeps {mem.get('raw_turns')} nearest + {mem.get('retrieve_k')} retrieved "
                         f"turns; use --raw {mem.get('raw_turns')} and --k <= {mem.get('retrieve_k')} so every variant's "
                         f"turns are all kept")
    var = variants(items, feats, smean, a.raw, a.k, a.method, a.window, a.seed, own=own)
    if a.whole_turns:                                      # after the draws above, so every segment keeps its random turns
        from eval.whole_turns import whole_turn_ids
        keep = whole_turn_ids(a.whole_turns, a.dataset)
        var = {k: [it for it in v if it["id"] in keep] for k, v in var.items()}
    ids = [r["id"] for r in var["nearest"]]
    print(f"{len(ids)} targets with more than {a.k} older turns are scored {len(var)} ways ({a.method}"
          f"{'; + own: the run picks its own older turns, true markers' if own else ''})", flush=True)
    batch = dict(max_tokens=a.max_tokens or data_cfg(cfg, saved_run=True)["max_tokens"])
    device = model.device
    scores = {name: score_pass(model, cfg, its, device, name, want_tokens=True, batch=batch)
              for name, its in var.items()}
    wc = video_word_counts(rows)
    videos = {r["id"]: r["video"] for r in items}
    subsets = {"all": ids, "possible": [], "rare": []}
    for it in var["nearest"]:
        full = next(r for r in items if r["id"] == it["id"])
        older = usable_older(full, feats, a.raw)
        h_any, h_rare = hit_lists(full, older, texts, a.raw, rare_words_of(wc, full["video"], a.rare_max))
        if any(h_any):
            subsets["possible"].append(it["id"])
        if any(h_rare):
            subsets["rare"].append(it["id"])
    # option A: the needed words' tokens (same words for every variant)
    pos = {"any": {}, "rare": {}}
    mismatch = 0
    for it in var["nearest"]:
        full = next(r for r in items if r["id"] == it["id"])
        older = usable_older(full, feats, a.raw)
        spans, rare_spans = needed_spans(full, older, texts, a.raw, rare_words_of(wc, full["video"], a.rare_max))
        ids_tok, offs = token_offsets(model.decoder, full["text"], model.cfg["max_target_tokens"])
        if list(ids_tok) != list(scores["nearest"][it["id"]]["ids"]):
            mismatch += 1                                            # tokenisation differs from the scored one: skip
            continue
        if spans:
            pos["any"][it["id"]] = token_positions(offs, spans)
        if rare_spans:
            pos["rare"][it["id"]] = token_positions(offs, rare_spans)
    res = dict(run=a.run, split=a.split, method=a.method, raw=a.raw, k=a.k, rare_max=a.rare_max)
    res["needed_words"] = dict(tokenisation_mismatch_skipped=mismatch)
    for kind, p in pos.items():
        ts = {v: token_scores(scores[v], p) for v in var}
        sub = [u for u in p if all(u in ts[v] for v in var)]
        res["needed_words"][kind] = dict(
            targets=len(sub), tokens=sum(ts["nearest"][u]["ntok"] for u in sub),
            nll={v: nll(ts[v], sub) for v in var} if sub else {},
            retrieved_minus_recency=diff_ci(ts["retrieved"], ts["recency"], sub, videos, seed=a.seed),
            retrieved_minus_random=diff_ci(ts["retrieved"], ts["random"], sub, videos, seed=a.seed),
            recency_minus_nearest=diff_ci(ts["recency"], ts["nearest"], sub, videos, seed=a.seed),
            **(dict(own_minus_retrieved=diff_ci(ts["own"], ts["retrieved"], sub, videos, seed=a.seed),
                    own_minus_recency=diff_ci(ts["own"], ts["recency"], sub, videos, seed=a.seed),
                    own_minus_random=diff_ci(ts["own"], ts["random"], sub, videos, seed=a.seed)) if own else {}))
    for name, sub in subsets.items():
        res[name] = dict(targets=len(sub),
                         nll={v: nll(scores[v], sub) for v in var} if sub else {},
                         retrieved_minus_recency=diff_ci(scores["retrieved"], scores["recency"], sub, videos, seed=a.seed),
                         retrieved_minus_random=diff_ci(scores["retrieved"], scores["random"], sub, videos, seed=a.seed),
                         recency_minus_nearest=diff_ci(scores["recency"], scores["nearest"], sub, videos, seed=a.seed),
                         **(dict(own_minus_retrieved=diff_ci(scores["own"], scores["retrieved"], sub, videos, seed=a.seed),
                                own_minus_recency=diff_ci(scores["own"], scores["recency"], sub, videos, seed=a.seed),
                                own_minus_random=diff_ci(scores["own"], scores["random"], sub, videos, seed=a.seed)) if own else {}))
    print(json.dumps(res, indent=1))
    out = a.out or os.path.join(a.run, f"retrieval_eval_{a.split}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
