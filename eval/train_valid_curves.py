"""Why does nearest 2 win? Check A (user 2026-12-25 10:42): training vs valid NLL per epoch for every run, from the
logs only (no GPU). Question: do runs with a longer memory overfit faster (training NLL falls faster, valid NLL
rises sooner or more steeply after its lowest point)?

Per run: every epoch's train NLL, valid NLL and their gap (valid - train); the best epoch; how much valid NLL rose
from its lowest point to one epoch later; how much training NLL fell in that epoch.

    python eval/train_valid_curves.py runs/*_s1                 # every run folder with a log.jsonl
    python eval/train_valid_curves.py runs/dyadic_retrieval_raw2_k2_from2a_frozenshubert_qwen_s1 runs/abl_nearest5_k2_qwen_s1
Writes train_valid_curves.csv (one row per run and epoch) next to the first run folder, or to --out.
"""
import argparse
import csv
import json
import os


def curve(run):
    p = os.path.join(run, "log.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    ep = [r for r in rows if "valid_nll" in r and "epoch" in r]
    return [dict(epoch=r["epoch"], train_nll=r.get("train_nll"), valid_nll=r["valid_nll"],
                 memory_gap=r.get("memory_gap"), older_gap=r.get("older_gap")) for r in ep]


def summary(c):
    if not c:
        return None
    b = min(range(len(c)), key=lambda i: c[i]["valid_nll"])
    nxt = c[b + 1] if b + 1 < len(c) else None
    tr = lambda r: r["train_nll"] if r["train_nll"] is not None else float("nan")      # noqa: E731
    return dict(best_epoch=c[b]["epoch"], best_valid=c[b]["valid_nll"], train_at_best=tr(c[b]),
                gap_at_best=c[b]["valid_nll"] - tr(c[b]), epochs=len(c),
                valid_rise_next=(nxt["valid_nll"] - c[b]["valid_nll"]) if nxt else None,
                train_drop_next=(tr(c[b]) - tr(nxt)) if nxt else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    table, rows = [], []
    for run in a.runs:
        c = curve(run)
        if not c:
            continue
        s = summary(c)
        name = os.path.basename(os.path.normpath(run))
        table.append((name, s))
        for r in c:
            rows.append(dict(run=name, **r, gap=(r["valid_nll"] - r["train_nll"]) if r["train_nll"] is not None
                             else None))
    if not table:
        raise SystemExit("no run folder with validation lines in log.jsonl")
    f = lambda x, p=3: "" if x is None else f"{x:.{p}f}"        # noqa: E731
    print(f"{'run':62s} {'best ep':>7s} {'valid':>6s} {'train':>6s} {'gap':>6s} {'valid +1 ep':>11s} "
          f"{'train -1 ep':>11s} {'epochs':>6s}")
    for name, s in sorted(table, key=lambda t: t[1]["best_valid"]):
        print(f"{name:62s} {s['best_epoch']:7d} {f(s['best_valid']):>6s} {f(s['train_at_best']):>6s} "
              f"{f(s['gap_at_best']):>6s} {f(s['valid_rise_next']):>11s} {f(s['train_drop_next']):>11s} "
              f"{s['epochs']:6d}")
    print("\nvalid +1 ep = valid NLL one epoch after the best minus the best (how fast it overfits); "
          "train -1 ep = how much training NLL fell in that epoch")
    out = a.out or os.path.join(os.path.dirname(os.path.normpath(a.runs[0])), "train_valid_curves.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "epoch", "train_nll", "valid_nll", "gap", "memory_gap", "older_gap"])
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
