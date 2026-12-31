"""eval/retrieval_check.py (centring 'history', windows) picks the SAME older turns as the trained model's
retrieval (model/memory.py retrieve_picks), on random data (user 2026-12-31: the check must match the model)."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from eval.retrieval_check import pick  # noqa: E402
from test_memory_retrieve import model  # noqa: E402


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("k,window", [(2, 3), (1, 5), (3, 2)])
def test_check_picks_equal_model_picks(seed, k, window):
    rng = np.random.default_rng(seed)
    d = 6
    E = int(rng.integers(k + 3, 10))                         # history entries, nearest first
    rel = rng.integers(0, 2, E)                               # 0 = self, 1 = partner (as the model)
    look = {0: rng.normal(size=d) * 3, 1: rng.normal(size=d) * 3}
    units, hist, frames, entry = {}, [], [], []
    for e in range(E):
        names = []
        for j in range(int(rng.integers(1, 3))):               # 1-2 units per turn
            u = f"e{e}u{j}"
            x = (rng.normal(size=(int(rng.integers(2, 12)), d)) + look[int(rel[e])]).astype(np.float32)
            units[u] = x
            names.append(u)
            frames.append(torch.from_numpy(x))
            entry.append(e)
        hist.append(dict(units=names, rel="self" if rel[e] == 0 else "partner"))
    q = (rng.normal(size=(int(rng.integers(3, 15)), d)) + look[0]).astype(np.float32)
    units["T"] = q
    item = dict(id="T", parts=["T"], history=hist)
    raw = 2
    older = hist[raw:]
    mine = pick(item, older, units, {}, "retrieve-window-signer", k, window, "history")
    mine = sorted(list(range(raw)) + [raw + j for j in mine])

    m = model(raw_turns=raw, retrieve_k=k, retrieve_window=window)
    mem = m.memory
    mem.retrieve_signer_mean = True
    theirs = mem.retrieve_picks(torch.ones(1, E, dtype=torch.bool), torch.from_numpy(rel)[None], frames,
                                torch.tensor(entry), [torch.from_numpy(q)])[0]
    assert mine == theirs
