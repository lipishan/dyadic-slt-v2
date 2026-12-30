"""Where do older turns help? (user 2026-12-23 21:03) Evaluation only, no training. A trained memory run scores the
same targets of a split four ways; only its memory changes:

  own     its memory as in training (2 nearest turns + older turns, as the run reads them)
  drop    the older turns removed (the raw nearest turns kept)       -> older_gap   = drop - own
  swap    the older turns taken from another conversation            -> swap_gap    = swap - own
  none    no memory at all                                          -> memory_gap  = none - own

Each difference is reported on three groups of tokens of the SAME targets (all targets with older turns):
  needed    tokens of the target's needed words: content words the nearest turns lack but some older turn holds
            (chosen once from the English, the same for every variant; data/older_memory.content_words)
  other     every other token of those targets
  all       all tokens (= the older_gap / older_swap_gap logged in training)
If older turns help the specific items that need them, the needed tokens gain much more than the other tokens.
"none - drop" on the other tokens shows what the nearest turns give the rest of the turn (the flow of the conversation).
95% intervals from a bootstrap over conversations (paired: same targets in every variant).

    python eval/older_words.py --run runs/dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen_s1 --split valid
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data.older_memory import content_words, drop_older, has_older, swap_older  # noqa: E402
from eval.analyses import lemma, words  # noqa: E402
from eval.metrics import draws  # noqa: E402

VARIANTS = ("own", "drop", "swap", "none")


def needed_words(item, texts, raw):
    """content words of the target that none of the raw nearest entries holds but some older entry does"""
    of = lambda entries: set().union(set(), *[content_words(texts.get(u, "")) for h in entries for u in h["units"]])
    return (content_words(item["text"]) - of(item["history"][:raw])) & of(item["history"][raw:])


def word_spans(text, need):
    return [(a, b) for w, a, b, _ in words(text) if lemma(w) in need]


def split_tokens(offsets, spans):
    """-> (needed token positions, other token positions); a token is needed if its characters overlap a needed word;
    tokens with no characters (end of text) count as other."""
    need = [k for k, (a, b) in enumerate(offsets) if b > a and any(a < e and b > s for s, e in spans)]
    other = [k for k in range(len(offsets)) if k not in set(need)]
    return need, other


def group_sums(scores, positions):
    """{id: [tok_lp]} + {id: [positions]} -> {id: (summed log-prob, tokens)} over those positions"""
    return {u: (float(sum(scores[u][k] for k in pos)), len(pos)) for u, pos in positions.items()
            if u in scores and pos and max(pos) < len(scores[u])}


def diff_ci(a, b, ids, videos, n=1000, seed=0):
    """NLL per token of variant b minus variant a on ids (positive = b is worse than a), 95% bootstrap over
    conversations; called with a = the fuller memory, so positive = the removed part helps"""
    ids = [u for u in ids if u in a and u in b]
    if not ids:
        return dict(diff=None, targets=0)
    v = np.array([videos[u] for u in ids])
    la, lb = np.array([a[u][0] for u in ids]), np.array([b[u][0] for u in ids])
    nt = np.array([a[u][1] for u in ids])
    point = (la.sum() - lb.sum()) / max(nt.sum(), 1)                 # = NLL(b) - NLL(a)
    boot = [(la[d].sum() - lb[d].sum()) / max(nt[d].sum(), 1) for d in draws(v, n, seed)]
    return dict(diff=float(point), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                targets=len(ids), tokens=int(nt.sum()), conversations=int(len(set(v))))


def report(tok, positions, videos, seed=0):
    """tok: {variant: {id: [tok_lp]}}, positions: {group: {id: [pos]}} -> {group: {nll per variant, gaps with CI}}"""
    out = {}
    for g, pos in positions.items():
        s = {v: group_sums(tok[v], pos) for v in VARIANTS}
        ids = [u for u in pos if all(u in s[v] for v in VARIANTS)]
        nll = {v: -sum(s[v][u][0] for u in ids) / max(sum(s[v][u][1] for u in ids), 1) for v in VARIANTS}
        out[g] = dict(targets=len(ids), tokens=sum(s["own"][u][1] for u in ids), nll=nll,
                      older_gap=diff_ci(s["own"], s["drop"], ids, videos, seed=seed),
                      swap_gap=diff_ci(s["own"], s["swap"], ids, videos, seed=seed),
                      memory_gap=diff_ci(s["own"], s["none"], ids, videos, seed=seed),
                      nearest_gap=diff_ci(s["drop"], s["none"], ids, videos, seed=seed))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    ap.add_argument("--max_seconds", type=float, default=60.0, help="targets longer than this are left out")
    ap.add_argument("--whole_turns", metavar="EVAL_DIR", default=None, help="only the segments of the turns scored in "
                    "the main table (eval_test of the main model)")
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv", help="with --whole_turns: the turns of the data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from eval.evaluate import load_run, read_list, score_pass, token_offsets
    from model.build import data_cfg, make_dataset
    cfg, model = load_run(a.run, a.ckpt)
    mem = (cfg.get("model") or {}).get("memory") or {}
    raw = mem.get("raw_turns", 2)
    d = data_cfg(cfg, saved_run=True)
    texts = {r["id"]: r.get("text", "") for r in csv.DictReader(open(d["units"], encoding="utf-8"))}
    index = make_dataset(cfg, None, items=[]).index
    items = []
    for r in read_list(d[a.split]):
        r.setdefault("parts", [r["id"]])
        if d.get("max_history"):          # the model sees only the nearest max_history entries (OpenASL: 64): needed
            r["history"] = r.get("history", [])[:d["max_history"]]     # words are defined on those only (2026-12-28)
        if all(p in index for p in r["parts"]) and float(r["end"]) - float(r["start"]) <= a.max_seconds:
            items.append(r)
    items = [it for it in items if has_older(it, raw)]
    var = dict(own=items, drop=[drop_older(it, raw) for it in items], swap=swap_older(items, raw, a.seed),
               none=[dict(it, history=[]) for it in items])
    if a.whole_turns:                                      # after the draws above, so every segment keeps its random turns
        from eval.whole_turns import whole_turn_ids
        keep = whole_turn_ids(a.whole_turns, a.dataset)
        var = {k: [it for it in v if it["id"] in keep] for k, v in var.items()}
        items = var["own"]
    print(f"{a.split}: {len(items)} targets with older turns (raw {raw}), scored 4 ways", flush=True)
    batch = dict(max_tokens=d["max_tokens"])
    tok, ids_of = {}, {}
    for name, its in var.items():
        sc = score_pass(model, cfg, its, model.device, name, want_tokens=True, batch=batch)
        tok[name] = {u: r["tok_lp"] for u, r in sc.items()}
        if name == "own":
            ids_of = {u: r["ids"] for u, r in sc.items()}
    pos = {"needed": {}, "other": {}, "all": {}}
    mismatch = 0
    for it in items:
        if it["id"] not in ids_of:
            continue
        t_ids, offs = token_offsets(model.decoder, it["text"], model.cfg["max_target_tokens"])
        if list(t_ids) != list(ids_of[it["id"]]):
            mismatch += 1
            continue
        need, other = split_tokens(offs, word_spans(it["text"], needed_words(it, texts, raw)))
        pos["all"][it["id"]] = need + other
        pos["other"][it["id"]] = other
        if need:
            pos["needed"][it["id"]] = need
    videos = {it["id"]: it["video"] for it in items}
    res = dict(run=a.run, split=a.split, raw=raw, targets=len(items), tokenisation_mismatch_skipped=mismatch,
               with_needed_words=len(pos["needed"]), groups=report(tok, pos, videos, a.seed))
    res["groups"]["other_of_needed_targets"] = report(
        tok, {"g": {u: pos["other"][u] for u in pos["needed"]}}, videos, a.seed)["g"]
    print(json.dumps(res, indent=1))
    g = res["groups"]
    print("\nNLL per token, gap = variant minus own (positive = that memory helps), [95% CI]:")
    for name in ("needed", "other_of_needed_targets", "all"):
        r = g[name]

        def f(k):
            x = r[k]
            return "n/a" if x.get("diff") is None else f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
        print(f"  {name:24s} {r['targets']:4d} targets {r['tokens']:6d} tokens | older {f('older_gap')} | "
              f"swap {f('swap_gap')} | all memory {f('memory_gap')} | nearest turns {f('nearest_gap')}")
    out = a.out or os.path.join(a.run, f"older_words_{a.split}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
