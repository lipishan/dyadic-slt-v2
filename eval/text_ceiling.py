"""Text ceiling (T1, 2026-12-18): how much does the English of earlier sentences help a plain language model predict
the next sentence? No video, no training: Qwen3-1.7B-Base scores each target sentence after the gold English of its k
nearest earlier sentences (same video), and after k sentences from ANOTHER video (control: any text vs this text).

    python eval/text_ceiling.py --list data-bin/openasl/lists/openasl_valid.jsonl \
        --units data-bin/openasl/lists/openasl_units.csv --out runs/text_ceiling/openasl_valid.csv

Reading: own_k - none = what context gives (any text + content); own_k - other_k = what THIS context's content gives
(the part a memory could carry). Near 0 -> the data has little context to offer, so no memory design can gain much.
Same idea as E0 on dyadic text (k 1: +0.52 nats/token). Gains are in nats per target token (positive = context helps),
with 95% CIs from a bootstrap over videos.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model.data import other_conversation_pick, read_texts  # noqa: E402


def context_text(history, texts, k):
    """k nearest earlier entries (history is nearest first) -> their English, oldest first, one per line."""
    rows = [" ".join(texts.get(u, "") for u in h["units"]).strip() for h in history[:k]]
    return [r for r in rows[::-1] if r]


@torch.no_grad()
def score(model, tok, prompts, targets, device, max_context_tokens=1024):
    """NLL (sum, nats) and token count of each target after its prompt. The target is tokenised on its own, so its
    tokens are identical in every condition; the prompt is cut from the left if too long."""
    seqs, tlen = [], []
    for p, t in zip(prompts, targets):
        pi = tok(p, add_special_tokens=False).input_ids[-max_context_tokens:] or [tok.eos_token_id]   # never empty
        ti = tok(" " + t, add_special_tokens=False).input_ids
        seqs.append(pi + ti)
        tlen.append(len(ti))
    S, L = max(map(len, seqs)), max(tlen)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(seqs), S), pad, dtype=torch.long)
    mask = torch.zeros(len(seqs), S, dtype=torch.long)
    for i, s in enumerate(seqs):                                  # left padding: every target ends at the last position
        ids[i, S - len(s):] = torch.tensor(s)
        mask[i, S - len(s):] = 1
    ids, mask = ids.to(device), mask.to(device)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=L + 1)
    logp = torch.log_softmax(out.logits[:, :-1].float(), -1)       # positions S-L-1 .. S-2 predict S-L .. S-1
    gold = ids[:, S - L:]
    lp = logp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    keep = torch.arange(L, device=device).unsqueeze(0) >= (L - torch.tensor(tlen, device=device)).unsqueeze(1)
    return (-(lp * keep).sum(1)).tolist(), tlen


def bootstrap(rows, a, b, n=1000, seed=0):
    """Gain b -> a in nats per token (NLL_b - NLL_a, positive = a better), 95% CI over videos."""
    by = {}
    for r in rows:
        x = by.setdefault(r["video"], [0.0, 0.0, 0])
        x[0] += r[b] - r[a]
        x[2] += r["ntok"]
    vids = list(by)
    est = sum(by[v][0] for v in vids) / max(sum(by[v][2] for v in vids), 1)
    rng = random.Random(seed)
    sims = []
    for _ in range(n):
        s = [by[rng.choice(vids)] for _ in vids]
        sims.append(sum(x[0] for x in s) / max(sum(x[2] for x in s), 1))
    sims.sort()
    return est, sims[int(0.025 * n)], sims[int(0.975 * n) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="jsonl list with history (e.g. openasl_valid.jsonl)")
    ap.add_argument("--units", required=True, help="units CSV with id + text (gold English of every sentence)")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n", type=int, default=None, help="only the first n targets (quick look)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="per-target CSV; the summary is printed and saved as .json")
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()
    texts = read_texts(a.units, "text")
    items = [json.loads(l) for l in open(a.list, encoding="utf-8") if l.strip()][: a.n]
    items = [dict(r, history=r.get("history", [])) for r in items]
    other = other_conversation_pick(items, "history", random.Random(a.seed))
    n_hist = sum(bool(r["history"]) for r in items)
    print(f"{len(items)} targets ({n_hist} with earlier sentences), ks {a.ks}, model {a.model}, device {device}",
          flush=True)

    conds = {"none": [[] for _ in items]}
    for k in a.ks:
        conds[f"own_{k}"] = [context_text(r["history"], texts, k) for r in items]
        conds[f"other_{k}"] = [context_text(o or [], texts, k) for o in other]
    rows = [dict(id=r["id"], video=r["video"], ntok=0, n_hist=len(r["history"])) for r in items]
    t0, done, total = time.time(), 0, len(conds) * len(items)
    for name, ctx in conds.items():
        for i in range(0, len(items), a.batch_size):
            idx = range(i, min(i + a.batch_size, len(items)))
            prompts = ["\n".join(ctx[j]) + "\n" for j in idx]      # "\n" alone when there is no context
            nll, nt = score(model, tok, prompts, [items[j]["text"] for j in idx], device)
            for j, x, n in zip(idx, nll, nt):
                rows[j][name] = x
                rows[j]["ntok"] = n
            done += len(idx)
            if (i // a.batch_size) % 20 == 0 or done == total:
                el = time.time() - t0
                print(f"  [{done}/{total}] {name}: {el / 60:.1f} min so far, about "
                      f"{el / done * (total - done) / 60:.1f} min left", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ntok = sum(r["ntok"] for r in rows)
    summ = dict(targets=len(rows), with_history=n_hist, nll={c: sum(r[c] for r in rows) / ntok for c in conds})
    print("\nRESULT (nats per target token; gain = lower NLL with context, 95% CI over videos)")
    print("NLL: " + ", ".join(f"{c} {v:.3f}" for c, v in summ["nll"].items()))
    for k in a.ks:
        for a_, b_, label in ((f"own_{k}", "none", "context vs none"), (f"own_{k}", f"other_{k}", "content: own vs other video"),
                              (f"other_{k}", "none", "any text vs none")):
            e, lo, hi = bootstrap(rows, a_, b_)
            summ[f"{a_}_vs_{b_}"] = dict(gain=e, lo=lo, hi=hi)
            print(f"  k {k:>2} {label:30s} {e:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    json.dump(summ, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
