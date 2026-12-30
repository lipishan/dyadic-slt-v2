"""What do the translations of a model look like? (user, 2026-12-30: why does text memory have a better NLL but a lower
BLEU-4?)  CPU only, reads the saved translations, one output per turn (eval_test_turns).

    python eval/output_checks.py NAME=RUN [NAME=RUN ...]      # the first one is the model the others are compared with

1. length: words written per 100 reference words, BLEU's brevity penalty (1 = not too short), short / long / empty outputs
2. repetition: outputs with a run-on (the same 4 words 4+ times), 4-word sequences repeated inside an output, and 4-word
   sequences copied from the model's own earlier translations of the conversation (the reference's own rate next to it)
3. BLEU-1, BLEU-4 and ROUGE-L without the run-on turns, only on turns that also have an NLL, and only on the longer ones
4. by number of earlier turns: if errors in the remembered text add up, the gap to the first model should grow
"""
import argparse
import os
import sys
from collections import Counter

import pandas as pd
from sacrebleu.metrics import BLEU

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval.metrics import rouge_l  # noqa: E402


def grams(text, n=4):
    w = text.lower().split()
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def run_on(text):
    return max(Counter(grams(text)).values(), default=0) >= 4


def load(run):
    f = os.path.join(run, "eval_test_turns", "units.csv")
    d = pd.read_csv(f, keep_default_na=False)
    d["hyp"], d["ref"] = d["hyp"].astype(str), d["ref"].astype(str)
    d["has_nll"] = pd.to_numeric(d["logp"], errors="coerce").notna()
    d["n_entries"] = d["n_entries"].astype(int)
    return d.set_index("id")


def bleu(d, n):
    return BLEU(max_ngram_order=n).corpus_score(d["hyp"].tolist(), [d["ref"].tolist()])


def copied(d, col):
    """share of 4-word sequences in `col` that already occur in the model's own outputs for earlier turns (file order =
    time order inside a conversation)"""
    hit = tot = 0
    for _, g in d.groupby("video", sort=False):
        seen = set()
        for r in g.itertuples():
            x = grams(getattr(r, col))
            hit, tot = hit + sum(y in seen for y in x), tot + len(x)
            seen |= set(grams(r.hyp))
    return 100 * hit / max(tot, 1)


def copy_split(d):
    """the generated 4-word sequences (every occurrence) that already occur in the model's own earlier outputs, split by
    whether the current reference also has them: % of all generated 4-word sequences (copied, in reference, not in it);
    then the reference's own rate: its 4-word sequences that already occur in the REFERENCES of earlier turns"""
    n = good = bad = rn = rhit = 0
    for _, g in d.groupby("video", sort=False):
        seen, seen_ref = set(), set()
        for r in g.itertuples():
            h, ref = grams(r.hyp), grams(r.ref)
            own = set(ref)
            n, rn = n + len(h), rn + len(ref)
            good += sum(y in seen and y in own for y in h)
            bad += sum(y in seen and y not in own for y in h)
            rhit += sum(y in seen_ref for y in ref)
            seen |= set(h)
            seen_ref |= own
    n, rn = max(n, 1), max(rn, 1)
    return 100 * (good + bad) / n, 100 * good / n, 100 * bad / n, 100 * rhit / rn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="NAME=RUN")
    a = ap.parse_args(argv)
    D = {n: load(r) for n, r in (x.split("=", 1) for x in a.runs)}
    first = next(iter(D.values()))
    if any(list(d.index) != list(first.index) for d in D.values()):
        raise SystemExit("the runs do not hold the same turns")
    print(f"{len(first)} turns, {first['video'].nunique()} conversations")
    print(f"\n1. length\n{'':22s}{'words/100 ref':>14s}{'brevity pen.':>14s}{'<50% of ref':>13s}{'>150%':>8s}{'>300%':>8s}{'empty':>7s}")
    for n, d in D.items():
        h, r = d["hyp"].str.split().str.len(), d["ref"].str.split().str.len()
        print(f"{n:22s}{100 * h.sum() / r.sum():14.1f}{bleu(d, 4).bp:14.3f}{(h < 0.5 * r).sum():13d}{(h > 1.5 * r).sum():8d}"
              f"{(h > 3 * r).sum():8d}{(h == 0).sum():7d}")
    loops = {n: d["hyp"].map(run_on) for n, d in D.items()}
    print(f"\n2. repetition\n{'':22s}{'run-on turns':>14s}{'their words':>13s}{'repeated inside %':>19s}{'copied from earlier %':>23s}"
          f"{'(reference %)':>15s}")
    for n, d in D.items():
        g = [grams(x) for x in d["hyp"]]
        inside = 100 * sum(len(x) - len(set(x)) for x in g) / max(sum(map(len, g)), 1)
        print(f"{n:22s}{loops[n].sum():14d}{d['hyp'][loops[n]].str.split().str.len().sum():13d}{inside:19.1f}"
              f"{copied(d, 'hyp'):23.1f}{copied(d, 'ref'):15.1f}")
    print("\n2b. copied 4-word sequences: also in the current reference or not (% of all generated; run-on turns kept / left out)")
    print(f"{'':22s}{'copied':>8s}{'in reference':>14s}{'not in it':>11s}   |{'copied':>8s}{'in reference':>14s}{'not in it':>11s}")
    for n, d in D.items():
        x, y = copy_split(d), copy_split(d[~loops[n]])
        print(f"{n:22s}{x[0]:8.2f}{x[1]:14.2f}{x[2]:11.2f}   |{y[0]:8.2f}{y[1]:14.2f}{y[2]:11.2f}")
    print(f"references themselves: {copy_split(first)[3]:.2f}% of their 4-word sequences already occur in the references of earlier turns")
    any_loop = pd.concat(loops, axis=1).any(axis=1)
    rows = [("all turns", first.index == first.index), ("without run-on turns (of any model)", ~any_loop.to_numpy()),
            ("turns that have an NLL", first["has_nll"].to_numpy()), ("turns without an NLL (longer)", ~first["has_nll"].to_numpy())]
    for lo, hi, name in ((0, 0, "0"), (1, 3, "1-3"), (4, 10, "4-10"), (11, 10 ** 6, "11+")):
        rows.append((f"{name} earlier turns", first["n_entries"].between(lo, hi).to_numpy()))
    for k, title in ((0, "3. scores on parts of the test set"), (4, "4. by number of earlier turns")):
        print(f"\n{title}  (BLEU-1 / BLEU-4 / ROUGE-L / words per 100 reference words)")
        for name, keep in rows[k:k + 4]:
            if not keep.any():
                continue
            print(f"  {name} ({int(keep.sum())} turns)")
            for n, d in D.items():
                s = d[keep]
                L = 100 * s["hyp"].str.split().str.len().sum() / max(s["ref"].str.split().str.len().sum(), 1)
                print(f"    {n:22s}{bleu(s, 1).score:7.2f}{bleu(s, 4).score:7.2f}{rouge_l(s['hyp'].tolist(), s['ref'].tolist()).mean():7.2f}"
                      f"{L:8.1f}")
    print("\nexamples: the 5 longest run-on outputs of each model (first 200 letters)")
    for n, d in D.items():
        s = d[loops[n]]
        for i in s["hyp"].str.len().sort_values(ascending=False).index[:5]:
            print(f"  {n} {i}: {s.loc[i, 'hyp'][:200]}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
