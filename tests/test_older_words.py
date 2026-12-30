"""eval/older_words.py: needed words, token split, gap signs."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.older_words import needed_words, report, split_tokens, word_spans  # noqa: E402


def test_needed_words_are_in_an_older_turn_but_not_in_the_nearest():
    texts = {"n1": "we talked about school", "n2": "yes", "o1": "my brother lives in Austin", "o2": "pizza"}
    it = dict(text="does your brother like Austin and school", history=[
        dict(units=["n1"]), dict(units=["n2"]), dict(units=["o1"]), dict(units=["o2"])])
    need = needed_words(it, texts, raw=2)
    assert need == {"brother", "austin"}
    spans = word_spans(it["text"], need)
    assert [it["text"][a:b] for a, b in spans] == ["brother", "Austin"]
    offs = [(0, 4), (4, 9), (9, 17), (17, 22), (22, 29), (29, 33), (33, 40), (0, 0)]
    need_t, other_t = split_tokens(offs, spans)
    assert need_t == [2, 4] and other_t == [0, 1, 3, 5, 6, 7]


def test_gaps_are_positive_when_the_removed_memory_helps():
    # two conversations, two targets each; own is best, drop loses 1 nat on needed tokens only, none loses more
    ids = ["a1", "a2", "b1", "b2"]
    tok = {"own": {u: [-1.0, -1.0, -1.0] for u in ids},
           "drop": {u: [-2.0, -1.0, -1.0] for u in ids},          # token 0 = needed word
           "swap": {u: [-1.5, -1.0, -1.0] for u in ids},
           "none": {u: [-2.0, -2.0, -2.0] for u in ids}}
    pos = {"needed": {u: [0] for u in ids}, "other": {u: [1, 2] for u in ids}}
    videos = {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}
    r = report(tok, pos, videos)
    assert abs(r["needed"]["older_gap"]["diff"] - 1.0) < 1e-9 and abs(r["other"]["older_gap"]["diff"]) < 1e-9
    assert abs(r["needed"]["swap_gap"]["diff"] - 0.5) < 1e-9
    assert abs(r["other"]["memory_gap"]["diff"] - 1.0) < 1e-9 and abs(r["other"]["nearest_gap"]["diff"] - 1.0) < 1e-9
    assert abs(r["needed"]["nearest_gap"]["diff"]) < 1e-9 and r["needed"]["older_gap"]["conversations"] == 2


def test_older_words_runs_end_to_end(tmp_path, monkeypatch):
    import json
    import pytest
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    sys.path.insert(0, os.path.dirname(__file__))
    from helpers_pipeline import load_train, make_data, write_config
    from eval.older_words import main
    root = make_data(str(tmp_path))
    cfg = write_config(root, "m", extra=dict(train=dict(epochs=1)))
    load_train().main([cfg, "--seed", "1"])
    out = f"{root}/ow.json"
    main(["--run", f"{root}/runs/m_s1", "--split", "valid", "--out", out])
    r = json.load(open(out))
    g = r["groups"]
    assert r["targets"] > 0 and r["tokenisation_mismatch_skipped"] == 0
    assert set(g["all"]["nll"]) == {"own", "drop", "swap", "none"} and g["all"]["targets"] == r["targets"]
    assert g["all"]["tokens"] == g["other"]["tokens"] + g["needed"]["tokens"]
    assert g["all"]["older_gap"]["lo"] <= g["all"]["older_gap"]["hi"]
    # --whole_turns: only the segments of the main table's turns are scored
    from eval import whole_turns
    ids = [json.loads(x)["id"] for x in open(f"{root}/lists/valid.jsonl")][1::2]
    monkeypatch.setattr(whole_turns, "whole_turn_ids", lambda d, data: set(ids))
    main(["--run", f"{root}/runs/m_s1", "--split", "valid", "--out", out + "2", "--whole_turns", "x"])
    r2 = json.load(open(out + "2"))
    assert 0 < r2["targets"] < r["targets"]


def test_older_words_needed_words_use_only_the_history_the_model_sees(tmp_path, monkeypatch):
    """2026-12-28 (OpenASL, max_history 64): an earlier entry beyond data.max_history is never in the model's input, so
    it can neither give a needed word nor count as an older turn."""
    import json
    import pytest
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    sys.path.insert(0, os.path.dirname(__file__))
    from helpers_pipeline import load_train, make_data, write_config
    import eval.older_words as ow
    root = make_data(str(tmp_path))
    cfg = write_config(root, "m", extra=dict(train=dict(epochs=1), data=dict(max_history=3)))
    load_train().main([cfg, "--seed", "1"])
    seen = []
    real = ow.needed_words
    monkeypatch.setattr(ow, "needed_words", lambda it, texts, raw: seen.append(len(it["history"])) or real(it, texts, raw))
    out = f"{root}/ow.json"
    ow.main(["--run", f"{root}/runs/m_s1", "--split", "valid", "--out", out])
    assert seen and max(seen) <= 3
    assert json.load(open(out))["targets"] == len(seen)
