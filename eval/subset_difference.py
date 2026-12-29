"""Is the memory gain larger WITH a tag than WITHOUT it? (tracker 5.10; also usable for the labels of
eval/unit_labels.py: confirmed, history_clean, len_group.)

metrics.py --where gives memory vs no memory (B - A) inside one subset. This script tests the DIFFERENCE between two
subsets of the same test set, for every metric:

    (B - A on the targets with the tag) - (B - A on the targets without it)

with a 95% interval from a bootstrap over conversations: each resample draws conversations with replacement, and
both subsets are taken from the same resample (so a conversation's targets with and without the tag move together).
BLEU / chrF are corpus scores, recomputed inside each subset of each resample, as in metrics.py.
'P(larger with)' = share of resamples where memory helps more on the targets with the tag.

    python eval/subset_difference.py --a runs/NOMEM_s1/eval_test --b runs/MAIN_s1/eval_test \
        --tags data-bin/dyadasl/tags/tags.csv --tag answers_partner [--bleurt]
    python eval/subset_difference.py ... --tags data-bin/dyadasl/lists/labels_test.csv --tag confirmed
    python eval/subset_difference.py ... --tags labels_test.csv --tag len_group --value 0     (group 0 vs the rest)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval.metrics import CORPUS, draws, load_system, value  # noqa: E402


def better(metric, x):
    """higher is better except for the NLLs"""
    return -x if metric.startswith("NLL") else x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", required=True, help="eval dirs of system A (e.g. no memory)")
    ap.add_argument("--b", nargs="+", required=True, help="eval dirs of system B (e.g. memory), same targets")
    ap.add_argument("--tags", required=True, help="table with an id column and the tag column")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--value", type=int, default=1, help="'with' = tag == value (default 1); 'without' = the rest")
    ap.add_argument("--bleurt", action="store_true")
    ap.add_argument("--hyp_col", default="hyp")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ids, videos, A = load_system(a.a, a.hyp_col, None, a.bleurt, a.tags)
    import pandas as pd
    t = pd.read_csv(a.tags, keep_default_na=False)
    if a.tag not in t.columns:
        raise SystemExit(f"{a.tags} has no column {a.tag}")
    tag = dict(zip(t["id"], pd.to_numeric(t[a.tag], errors="coerce").fillna(-999).astype(int)))
    mask = np.array([tag.get(u, -999) == a.value for u in ids])      # a target missing from the table: 'without'
    ids_b, _, B = load_system(a.b, a.hyp_col, None, a.bleurt)
    pos = {u: i for i, u in enumerate(ids_b)}
    missing = [u for u in ids if u not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} targets of A are missing in B, e.g. {missing[:3]}")
    order = np.array([pos[u] for u in ids])
    B = [{k: v[order] for k, v in s.items()} for s in B]
    metrics = list(CORPUS) + ["ROUGE-L"] + (["BLEURT"] if a.bleurt else []) + ["NLL", "NLL/word"]
    alli = np.arange(len(ids))
    W, O = alli[mask], alli[~mask]
    nv = lambda idx: len(np.unique(videos[idx]))                       # noqa: E731
    print(f"{a.tag} == {a.value}: {len(W)} targets ({nv(W)} conversations) | rest: {len(O)} targets "
          f"({nv(O)} conversations); bootstrap over {nv(alli)} conversations, {a.n} resamples")
    if len(W) == 0 or len(O) == 0:
        raise SystemExit("one of the two groups is empty")
    D = draws(videos, a.n)
    res = dict(tag=a.tag, value=a.value, with_targets=int(len(W)), without_targets=int(len(O)), metrics={})
    print(f"{'metric':9s} {'B-A with':>9s} {'B-A rest':>9s} {'difference':>10s}  95% CI              P(larger with)")
    for m in metrics:
        gw = value(m, B, W) - value(m, A, W)
        go = value(m, B, O) - value(m, A, O)
        diffs = []
        for d in D:
            w, o = d[mask[d]], d[~mask[d]]
            if len(w) == 0 or len(o) == 0:
                continue
            diffs.append((value(m, B, w) - value(m, A, w)) - (value(m, B, o) - value(m, A, o)))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p = float(np.mean(better(m, diffs) > 0))
        res["metrics"][m] = dict(with_diff=gw, rest_diff=go, difference=gw - go, lo=lo, hi=hi, p_larger_with=p,
                                 resamples=len(diffs))
        print(f"{m:9s} {gw:+9.2f} {go:+9.2f} {gw - go:+10.2f}  [{lo:+.2f}, {hi:+.2f}]  {p:.3f}")
    print("(NLL rows: B-A below 0 = memory helps; 'larger with' then means a MORE negative difference)")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
