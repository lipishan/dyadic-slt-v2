"""The turns of the main table, for every other analysis (user, 2026-12-30 13:43: one uniform set of test data).

The main table scores one output per turn, and a turn has an NLL only if ALL its segments have one (at most 60 s each):
444 test outputs. The analyses that work on segments (memory gain, mentions, retrieval, hidden streams) use exactly the
segments of these turns with --whole_turns EVAL_DIR, where EVAL_DIR is the main model's eval_test.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval.join_turns import turn_table, unit_lines  # noqa: E402

DATASET = "dataset/dyadasl_v1.1.csv"


def whole_turn_ids(eval_dir, dataset=DATASET):
    """-> ids of the segments whose turn (same grouping as eval/join_turns.py) has an NLL for every one of its segments"""
    u = pd.read_csv(os.path.join(eval_dir, "units.csv"), dtype={"id": str, "video": str})
    turns = turn_table(dataset)
    groups = {}
    for r in u.itertuples():
        turn, signer, _ = turns[(r.video, unit_lines(r.id[len(r.video) + 2:]).replace("_", ""))]
        groups.setdefault((r.video, turn, signer), []).append((r.id, pd.notna(pd.to_numeric(r.logp, errors="coerce"))))
    keep = [g for g in groups.values() if all(ok for _, ok in g)]
    ids = {i for g in keep for i, _ in g}
    print(f"whole turns only: {len(keep)} turns ({len(ids)} segments) of {len(groups)} turns ({len(u)} segments)", flush=True)
    return ids


def main(argv=None):
    """labels table of eval/unit_labels.py + a column whole_turn (1 = segment of a turn scored in the main table)"""
    import argparse
    ap = argparse.ArgumentParser(description="add the column whole_turn to a labels table")
    ap.add_argument("--eval", required=True, help="eval_test of the main model")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default=DATASET)
    a = ap.parse_args(argv)
    keep = whole_turn_ids(a.eval, a.dataset)
    t = pd.read_csv(a.labels, dtype={"id": str}, keep_default_na=False)
    t["whole_turn"] = t["id"].isin(keep).astype(int)
    t.to_csv(a.out, index=False)
    for c in ("confirmed", "history_clean"):
        print(f"  {c}: {int(((t[c].astype(int) == 1) & (t.whole_turn == 1)).sum())} of {int(t.whole_turn.sum())} segments")
    print(f"-> {a.out}")


if __name__ == "__main__":
    from runlog import logged              # saves everything printed in runs/logs/
    logged(main)
