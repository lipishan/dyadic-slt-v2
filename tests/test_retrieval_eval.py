"""eval/retrieval_eval.py (user 2026-12-21): same targets scored with nearest / recency / retrieved / random older
turns; the variants differ only in WHICH older turns sit in memory (same count, same distance markers)."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from eval.retrieval_eval import variants, with_older  # noqa: E402


def test_with_older_keeps_count_order_and_markers():
    older = [dict(units=[f"o{i}"], dist=i + 3, rel="self" if i % 2 else "partner") for i in range(5)]
    item = dict(id="T", history=[dict(units=["n1"], dist=1), dict(units=["n2"], dist=2)] + older)
    v = with_older(item, older, [4, 1], raw=2, k=2)
    assert [h["units"][0] for h in v["history"]] == ["n1", "n2", "o1", "o4"]       # time order, nearest first
    assert [h["dist"] for h in v["history"]] == [1, 2, 3, 4]                       # markers of the recency turns
    assert v["history"][2]["rel"] == "self" and v["history"][3]["rel"] == "partner"  # true self/partner kept


def test_variants_score_the_same_targets_with_the_same_entry_count():
    import numpy as np
    rng = np.random.default_rng(0)
    feats = {u: rng.normal(size=(10, 4)) for u in ("T1", "T2", "n1", "n2", "o1", "o2", "o3")}
    hist = [dict(units=[u], dist=i + 1, rel="self") for i, u in enumerate(("n1", "n2", "o1", "o2", "o3"))]
    items = [dict(id="T1", video="V", text="x", parts=["T1"], history=hist),
             dict(id="T2", video="V", text="x", parts=["T2"], history=hist[:3])]          # 1 older turn: left out
    v = variants(items, feats, {}, raw=2, k=2, method="retrieve-window", window=5)
    assert [len(v[n]) for n in ("nearest", "recency", "retrieved", "random")] == [1, 1, 1, 1]
    assert len(v["nearest"][0]["history"]) == 2 and all(len(v[n][0]["history"]) == 4 for n in ("recency", "retrieved", "random"))
    assert [h["units"][0] for h in v["recency"][0]["history"]] == ["n1", "n2", "o1", "o2"]


def test_retrieval_eval_runs_end_to_end(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from helpers_pipeline import load_train, make_data, write_config
    from eval.retrieval_eval import main
    root = make_data(str(tmp_path))
    cfg = write_config(root, "m", extra=dict(train=dict(epochs=1)))
    load_train().main([cfg, "--seed", "1"])
    out = f"{root}/re.json"
    main(["--run", f"{root}/runs/m_s1", "--split", "valid", "--features", f"{root}/shubert/features.csv",
          "--raw", "2", "--k", "1", "--out", out])
    r = json.load(open(out))
    assert r["all"]["targets"] > 0 and set(r["all"]["nll"]) == {"nearest", "recency", "retrieved", "random"}
    assert r["all"]["retrieved_minus_recency"]["lo"] <= r["all"]["retrieved_minus_recency"]["hi"]
