import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.join_turns import join  # noqa: E402


def test_rows_of_a_turn_become_one_output():
    turns = {("v", "2"): ("t1", "A", 5.0), ("v", "1"): ("t1", "A", 0.0), ("v", "3"): ("t1", "B", 3.0),
             ("v", "4"): ("t2", "B", 9.0)}
    u = pd.DataFrame([dict(id=f"v__{i}", video="v", ref=f"r{i}", hyp=f"h{i}", seconds=1.0, n_entries=i, ntok=2,
                           logp=lp) for i, lp in ((2, -1.0), (1, -2.0), (3, -3.0), (4, None))])
    j = join(u, turns).set_index("id")
    assert len(j) == 3                                             # the back-channel of B (row 3) stays its own output
    assert j.loc["v__1", "ref"] == "r1 r2" and j.loc["v__1", "hyp"] == "h1 h2"      # time order
    assert j.loc["v__1", "logp"] == -3.0 and j.loc["v__1", "ntok"] == 4
    assert pd.isna(j.loc["v__4", "logp"])
