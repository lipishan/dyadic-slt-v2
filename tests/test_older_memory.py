"""Older-memory checks (data/older_memory.py; decision 2026-12-20): which targets have older turns, how the drop and
swap variants are built, the targeted subset, and the gap arithmetic. The train.py wiring is tested at the end."""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from data import older_memory as om  # noqa: E402


def H(*units, dist=1):
    return dict(units=list(units), rel="partner", dist=dist, same_turn=False)


def item(i, video, text, history):
    return dict(id=i, video=video, text=text, history=history)


TEXTS = {"A1": "I grew up in Ohio", "A2": "we moved to Texas", "A3": "my school was big",
         "B1": "the dog barked", "B2": "it rained", "B3": "a long story"}
ITEMS = [item("A4", "A", "Ohio was cold", [H("A3", dist=1), H("A2", dist=2), H("A1", dist=3)]),   # Ohio only in A1
         item("A5", "A", "Texas was hot", [H("A3", dist=1), H("A2", dist=2), H("A1", dist=3)]),   # Texas in a raw turn
         item("B4", "B", "the dog slept", [H("B3", dist=1), H("B2", dist=2), H("B1", dist=3)]),   # dog only in B1
         item("B9", "B", "short", [H("B3", dist=1)])]                                            # no older turns


def test_which_targets_have_older_turns_and_drop_keeps_the_raw_ones():
    assert [om.has_older(it, 2) for it in ITEMS] == [True, True, True, False]
    d = om.drop_older(ITEMS[0], 2)
    assert [h["units"] for h in d["history"]] == [["A3"], ["A2"]] and d["text"] == ITEMS[0]["text"]
    assert len(ITEMS[0]["history"]) == 3                                     # the original is not changed


def test_swap_keeps_own_raw_turns_and_takes_older_turns_from_another_video():
    out = om.swap_older(ITEMS, 2, seed=0)
    for own, sw in zip(ITEMS, out):
        assert sw["id"] == own["id"] and sw["text"] == own["text"]            # same target, same reference
        assert sw["history"][:2] == own["history"][:2]
        if om.has_older(own, 2):
            older = [u for h in sw["history"][2:] for u in h["units"]]
            assert older and all(u[0] != own["video"] for u in older)        # older turns from the other video
    assert out[3]["history"] == ITEMS[3]["history"]                          # nothing older to swap


def test_targeted_subset_needs_a_word_found_only_in_older_turns():
    assert om.content_words("The dogs barked at Ohio") == {"dog", "barked", "ohio"}
    assert [om.far_repeat(it, TEXTS, 2) for it in ITEMS] == [True, False, True, False]


def test_older_sets_and_gaps():
    s = om.older_sets(ITEMS, 2, TEXTS)
    assert [it["id"] for it in s["older_own"]] == ["A4", "A5", "B4"] and [it["id"] for it in s["far_own"]] == ["A4", "B4"]
    assert all(len(it["history"]) == 2 for it in s["older_drop"] + s["far_drop"])
    assert set(om.older_sets(ITEMS, 2, None)) == {"older_own", "older_drop", "older_swap"}   # no texts: no subset
    assert om.older_sets([ITEMS[3]], 2, TEXTS) == {}
    g = om.gaps(dict(older_own=2.0, older_drop=2.3, older_swap=2.1, far_own=1.5, far_drop=2.0, far_swap=1.6))
    assert g == pytest.approx(dict(older_gap=0.3, older_swap_gap=0.1, far_gap=0.5, far_swap_gap=0.1))


def test_train_builds_and_reports_the_older_gaps(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    sys.path.insert(0, os.path.dirname(__file__))
    from helpers_pipeline import load_train, make_data, write_config
    from model.build import make_dataset, make_loader
    from model.config import load_config
    train = load_train()
    root = make_data(str(tmp_path))
    cfg = load_config(write_config(root, "h", memory=dict(state="none", n_persistent=0, entry_mode="hybrid",
                                                          raw_turns=2, compress_tokens=2)))
    d = cfg["data"]
    valid_ds = make_dataset(cfg, d["valid"], max_seconds=d["valid_max_seconds"])
    gl = train.gap_loaders(cfg, valid_ds, make_loader(cfg, valid_ds, shuffle=False), None, d["valid_max_seconds"])
    ids = lambda k: sorted(i for b in gl[k] for i in b["ids"])
    assert ids("gap_own") == sorted(r["id"] for r in valid_ds.items)         # None = all of valid
    older = [r["id"] for r in valid_ds.items if len(r["history"]) > 2]
    assert older and ids("gap_older_own") == ids("gap_older_drop") == ids("gap_older_swap") == sorted(older)
    assert all(len(r["history"]) == 2 for r in gl["gap_older_drop"].dataset.items)
    # gap_report: fake NLL = 2 - 0.1 x (memory entries per target): more memory -> lower NLL
    fake = lambda model, loader, t, device: 2 - 0.1 * sum(len(r["history"]) for r in loader.dataset.items) / len(
        loader.dataset.items)
    monkeypatch.setattr(train, "mean_nll", fake)
    rep = train.gap_report(None, cfg, gl, {}, None)
    assert rep["older_gap"] > 0 and {"video_gap", "memory_gap", "older_swap_gap", "gap_set_nll"} <= set(rep)
