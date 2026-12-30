"""Why does nearest 2 win? Check C (user 2026-12-25 10:42). Evaluation only, no training.

eval/older_words.py defines a run's 'needed words' against that run's OWN nearest turns (2, 5 or 8), so its numbers
for nearest 2 / 5 / 8 are on different words and cannot be compared. Here every run is scored on the SAME valid
targets and the SAME words:

  targets   valid targets (<= --max_seconds, with stream files) that have older turns beyond the 2 nearest
  needed    tokens of the target's content words that the 2 nearest turns lack but some older turn holds (defined
            once from the English against the 2 nearest turns, for every run)
  other     the other tokens of the targets that have needed words;   all = every token of the targets

Each run is scored twice on these targets: with its own memory (as trained: its nearest turns + its 2 retrieved
older turns) and with no memory. Reported per group of tokens:
  NLL per token with memory, and memory gap = NLL(no memory) - NLL(memory)   (positive = memory helps)
  paired difference between runs: NLL(run) - NLL(first run)   (negative = that run does better on these tokens)
95% intervals from a bootstrap over conversations (same targets and tokens for every run). The first --runs entry
is the reference (nearest 2 = the main model). Runs are loaded one at a time (one Qwen on the GPU).

    python eval/nearest_compare.py --runs runs/dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen_s1 \
        runs/abl_nearest5_k2_qwen_s1 runs/abl_nearest8_k2_qwen_s1
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data.older_memory import has_older  # noqa: E402
from eval.older_words import diff_ci, group_sums, needed_words, split_tokens, word_spans  # noqa: E402

REF_NEAREST = 2


def targets_and_groups(items, texts, offsets_of):
    """-> positions {group: {id: [token positions]}} with needed words defined against the 2 nearest turns.
    offsets_of(text) -> (token ids, character offsets) of the reference."""
    pos = {"needed": {}, "other": {}, "all": {}}
    ids_of = {}
    for it in items:
        t_ids, offs = offsets_of(it["text"])
        ids_of[it["id"]] = list(t_ids)
        need, other = split_tokens(offs, word_spans(it["text"], needed_words(it, texts, REF_NEAREST)))
        pos["all"][it["id"]] = need + other
        if need:
            pos["needed"][it["id"]] = need
            pos["other"][it["id"]] = other
    return pos, ids_of


def nll(sums, ids):
    return -sum(sums[u][0] for u in ids) / max(sum(sums[u][1] for u in ids), 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="first = the reference (nearest 2, the main model)")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--max_seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import torch
    from eval.evaluate import load_run, read_list, score_pass, score_tokens, token_offsets
    from model.build import data_cfg, make_dataset
    tok, raw_of, pos, ids_of, videos, n_items = {}, {}, None, None, None, 0
    for run in a.runs:
        cfg, m = load_run(run, a.ckpt)
        d = data_cfg(cfg, saved_run=True)
        raw_of[run] = ((cfg.get("model") or {}).get("memory") or {}).get("raw_turns")
        if pos is None:                                   # targets and words: once, from the first run's data
            texts = {r["id"]: r.get("text", "") for r in csv.DictReader(open(d["units"], encoding="utf-8"))}
            index = make_dataset(cfg, None, items=[]).index
            items = []
            for r in read_list(d[a.split]):
                r.setdefault("parts", [r["id"]])
                if all(p in index for p in r["parts"]) and float(r["end"]) - float(r["start"]) <= a.max_seconds \
                        and has_older(r, REF_NEAREST):
                    items.append(r)
            n_items = len(items)
            pos, ids_of = targets_and_groups(
                items, texts, lambda t: token_offsets(m.decoder, t, score_tokens(m)))
            videos = {it["id"]: it["video"] for it in items}
            list_path = d[a.split]
            print(f"{a.split}: {n_items} targets with older turns beyond the 2 nearest; {len(pos['needed'])} with "
                  f"needed words", flush=True)
        elif d[a.split] != list_path:
            raise SystemExit(f"{run} reads another {a.split} list ({d[a.split]} vs {list_path}): not the same targets")
        batch = dict(max_tokens=d["max_tokens"])
        name = os.path.basename(os.path.normpath(run))
        tok[run] = {}
        for var, its in (("own", items), ("none", [dict(it, history=[]) for it in items])):
            sc = score_pass(m, cfg, its, m.device, f"{name} {var}", want_tokens=True, batch=batch)
            bad = [u for u, r in sc.items() if r["ids"] != ids_of[u]]
            if bad:
                raise SystemExit(f"{run}: reference tokens differ from the first run's ({len(bad)} targets)")
            tok[run][var] = {u: r["tok_lp"] for u, r in sc.items()}
        m = None                                          # free the GPU before the next run
        torch.cuda.empty_cache()
    ref = a.runs[0]
    res = dict(split=a.split, targets=n_items, nearest_reference=REF_NEAREST, runs={}, vs_reference={})
    groups = dict(needed=pos["needed"], other_of_needed_targets=pos["other"], all=pos["all"])
    sums = {run: {v: {g: group_sums(tok[run][v], p) for g, p in groups.items()} for v in ("own", "none")}
            for run in a.runs}
    for g, p in groups.items():
        ids = [u for u in p if all(u in sums[r][v][g] for r in a.runs for v in ("own", "none"))]
        for run in a.runs:
            s = sums[run]
            res["runs"].setdefault(run, dict(raw_turns=raw_of[run]))[g] = dict(
                targets=len(ids), tokens=sum(s["own"][g][u][1] for u in ids), nll=nll(s["own"][g], ids),
                nll_no_memory=nll(s["none"][g], ids),
                memory_gap=diff_ci(s["own"][g], s["none"][g], ids, videos, seed=a.seed))
        for run in a.runs[1:]:
            # diff_ci(x, y) = NLL(y) - NLL(x): here NLL(run) - NLL(reference), negative = the run does better
            res["vs_reference"].setdefault(run, {})[g] = diff_ci(sums[ref]["own"][g], sums[run]["own"][g], ids,
                                                                  videos, seed=a.seed)
    fmt = lambda x: "n/a" if x.get("diff") is None else f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"  # noqa
    for g in groups:
        print(f"\n{g}: {res['runs'][ref][g]['targets']} targets, {res['runs'][ref][g]['tokens']} tokens")
        print(f"  {'run':58s} {'nearest':>7s} {'NLL':>6s}  memory gap [95% CI]          vs first run [95% CI]")
        for run in a.runs:
            r = res["runs"][run][g]
            vs = fmt(res["vs_reference"][run][g]) if run != ref else "(reference)"
            print(f"  {os.path.basename(os.path.normpath(run)):58s} {str(raw_of[run]):>7s} {r['nll']:6.3f}  "
                  f"{fmt(r['memory_gap']):28s} {vs}")
    out = a.out or os.path.join(ref, f"nearest_compare_{a.split}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"\n-> {out}", flush=True)


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
