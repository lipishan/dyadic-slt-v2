"""--whole_turns: every analysis uses the segments of the turns that have an NLL in the main table (user, 2026-12-30)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import analyses, join_turns, whole_turns  # noqa: E402


def make(tmp_path):
    data = tmp_path / "data.csv"
    pd.DataFrame([dict(video="v", lines=str(k), turn_id=t, signer=s, start=k) for k, t, s in
                  ((1, 1, "A"), (2, 1, "A"), (3, 1, "B"), (4, 2, "B"), (5, 3, "A"))]).to_csv(data, index=False)
    d = tmp_path / "run" / "eval_test"
    d.mkdir(parents=True)
    rows = [dict(id=f"v__{k}", video="v", ref="a b", hyp="a", seconds=1, n_entries=0, ntok=2, logp=lp, logp_nomem=n,
                 logp_swapmem=w, logp_swapvid=n) for k, lp, n, w in
            ((1, -2, -4, -5), (2, None, None, None), (3, -1, -2, -3), (4, -2, -6, -8), (5, None, None, None))]
    pd.DataFrame(rows).to_csv(d / "units.csv", index=False)
    return str(data), str(d)


def test_a_turn_counts_only_if_all_its_segments_have_an_nll_and_matches_join_turns(tmp_path):
    data, d = make(tmp_path)
    ids = whole_turns.whole_turn_ids(d, data)
    assert ids == {"v__3", "v__4"}                        # turn 1 of A has a long segment; B's back-channel is its own turn
    j = join_turns.join(pd.read_csv(os.path.join(d, "units.csv")), join_turns.turn_table(data))
    assert j["logp"].notna().sum() == 2


def test_gains_use_the_same_turns_and_another_conversation(tmp_path, capsys):
    data, d = make(tmp_path)
    r = analyses.main(["gains", "--eval", f"real={d}", f"other={d}@swapmem", "--whole_turns", d, "--dataset", data])
    assert abs(r["real"][0] - (1 + 4) / 4) < 1e-9 and abs(r["other"][0] + (1 + 2) / 4) < 1e-9
    r = analyses.main(["gains", "--eval", f"real={d}"])   # without the switch: all scored segments again
    assert abs(r["real"][0] - (2 + 1 + 4) / 6) < 1e-9


def test_labels_get_the_column(tmp_path):
    data, d = make(tmp_path)
    lab = tmp_path / "l.csv"
    pd.DataFrame([dict(id=f"v__{k}", confirmed=1, history_clean=k % 2) for k in range(1, 6)]).to_csv(lab, index=False)
    whole_turns.main(["--eval", d, "--labels", str(lab), "--out", str(tmp_path / "o.csv"), "--dataset", data])
    assert pd.read_csv(tmp_path / "o.csv").whole_turn.tolist() == [0, 0, 1, 1, 0]
