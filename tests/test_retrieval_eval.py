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


def test_retrieval_eval_runs_end_to_end(tmp_path, monkeypatch):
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
    assert r["needed_words"]["tokenisation_mismatch_skipped"] == 0 and {"any", "rare"} <= set(r["needed_words"])
    # --whole_turns: only the segments of the main table's turns are scored
    from eval import whole_turns
    ids = [json.loads(x)["id"] for x in open(f"{root}/lists/valid.jsonl")][1::2]
    monkeypatch.setattr(whole_turns, "whole_turn_ids", lambda d, data: set(ids))
    main(["--run", f"{root}/runs/m_s1", "--split", "valid", "--features", f"{root}/shubert/features.csv",
          "--raw", "2", "--k", "1", "--out", out + "2", "--whole_turns", "x"])
    r2 = json.load(open(out + "2"))
    assert 0 < r2["all"]["targets"] < r["all"]["targets"]


def test_needed_word_tokens_are_found_and_scored():
    """option A: the needed words (not in the raw nearest turns, but in some older turn) -> their token positions ->
    NLL over those tokens only."""
    from eval.retrieval_eval import needed_spans, token_positions, token_scores
    texts = {"n1": "hello there", "n2": "we met", "o1": "sarah from boston", "o2": "the weather"}
    hist = [dict(units=[u]) for u in ("n1", "n2", "o1", "o2")]
    item = dict(text="We met Sarah in Boston today", history=hist)
    spans, rare = needed_spans(item, hist[2:], texts, raw=2, rare_words={"boston"})
    text = item["text"]
    assert [text[a:b] for a, b in spans] == ["Sarah", "Boston"]            # "met" is in a raw turn; "today" nowhere
    assert [text[a:b] for a, b in rare] == ["Boston"]
    offs = [(0, 2), (2, 6), (6, 9), (9, 12), (12, 15), (15, 22), (22, 28), (28, 28)]   # "We| met| Sa|rah| in| Boston| today|eos"
    assert token_positions(offs, spans) == [2, 3, 5]                       # a word over 2 tokens counts both
    sc = token_scores({"T": dict(tok_lp=[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -0.1])}, {"T": [2, 3, 5]})
    assert sc == {"T": dict(logp=-13.0, ntok=3)}


def test_own_variant_gives_the_retrieval_run_all_older_turns_with_true_markers():
    """option A (user 2026-12-26): for a retrieval run, a 5th variant = all older turns with their true markers, so
    the run makes its own picks exactly as at test; the 4 others are unchanged."""
    import numpy as np
    rng = np.random.default_rng(0)
    feats = {u: rng.normal(size=(10, 4)) for u in ("T1", "n1", "n2", "o1", "o2", "o3")}
    hist = [dict(units=[u], dist=i + 1, rel="self") for i, u in enumerate(("n1", "n2", "o1", "o2", "o3"))]
    items = [dict(id="T1", video="V", text="x", parts=["T1"], history=hist)]
    v4 = variants(items, feats, {}, raw=2, k=2, method="retrieve-window", window=5)
    v5 = variants(items, feats, {}, raw=2, k=2, method="retrieve-window", window=5, own=True)
    assert set(v4) == {"nearest", "recency", "retrieved", "random"} and set(v5) == set(v4) | {"own"}
    assert all(v4[n] == v5[n] for n in v4)                                   # the as-built variants do not change
    own = v5["own"][0]["history"]
    assert [h["units"][0] for h in own] == ["n1", "n2", "o1", "o2", "o3"] and [h["dist"] for h in own] == [1, 2, 3, 4, 5]
