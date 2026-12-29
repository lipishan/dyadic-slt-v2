"""One output per TURN (user, 2026-12-28 16:43): joins the outputs of an eval dir that belong to the same turn.

The model translates every annotated row on its own. Here the rows of one signer in one turn are joined in time order,
the translations and the references the same way, and the likelihoods are summed (a turn has a likelihood only if all its
rows have one). A back-channel is its own turn, because another person signs it. No training or translation is needed.

  python eval/join_turns.py runs/A/eval_test runs/B/eval_test      -> runs/A/eval_test_turns/units.csv, ...
Then score them with eval/metrics.py as usual.
"""
import argparse
import os
import sys

import pandas as pd

SUMS = ["seconds", "ntok", "logp", "logp_nomem", "logp_swapmem", "logp_swapvid"]


def turn_table(path):
    """-> {(video, lines): (turn_id, signer, start)} of the dataset table."""
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {(r.video, unit_lines(r.lines)): (r.turn_id, r.signer, float(r.start)) for r in d.itertuples()}


def unit_lines(lines):
    return lines.replace(" ", "")


def join(units, turns):
    rows = []
    for r in units.to_dict("records"):
        key = (r["video"], unit_lines(str(r["id"])[len(r["video"]) + 2:]).replace("_", ""))
        if key not in turns:
            raise SystemExit(f"{r['id']}: not in the dataset table")
        r["_turn"], r["_signer"], r["_start"] = turns[key]
        rows.append(r)
    df = pd.DataFrame(rows).sort_values(["video", "_start"], kind="stable")
    out = []
    for (v, t, s), g in df.groupby(["video", "_turn", "_signer"], sort=False):
        o = dict(id=g["id"].iloc[0], video=v, n_rows=len(g), n_entries=int(g["n_entries"].iloc[0]),
                 ref=" ".join(g["ref"].fillna("").astype(str)).strip(), hyp=" ".join(g["hyp"].fillna("").astype(str)).strip())
        for c in SUMS:
            if c in g:
                x = pd.to_numeric(g[c], errors="coerce")
                o[c] = x.sum() if x.notna().all() else float("nan")
        out.append(o)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--dataset", default="dataset/dyadasl_v1.1.csv")
    a = ap.parse_args(argv)
    turns = turn_table(a.dataset)
    for d in a.dirs:
        u = pd.read_csv(os.path.join(d, "units.csv"))
        j = join(u, turns)
        o = d.rstrip("/") + "_turns"
        os.makedirs(o, exist_ok=True)
        j.to_csv(os.path.join(o, "units.csv"), index=False)
        print(f"{d}: {len(u)} rows -> {len(j)} turns ({int((j.n_rows > 1).sum())} with several rows) -> {o}", flush=True)
    return 0


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
