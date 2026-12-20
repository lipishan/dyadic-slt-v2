"""Older-memory checks for the hybrid (ECHO) memory (decision 2026-12-20; related-work point 16): does the decoder use
the OLDER, compressed turns, or only the raw recent ones?

The memory of a target is its history list, nearest first; with entry_mode hybrid the first `raw` entries are read as
raw frames and every later entry ("older") is compressed. On the targets that HAVE older entries, the same targets are
scored three ways (same reference tokens, so NLL differences come only from the memory change):
  own     full memory
  drop    history[:raw]: older turns removed (Khandelwal et al. 2018; CHARP 2024: last-k-turns probing)
  swap    own raw turns + another conversation's older turns (Sankar et al. 2019; li2020multiencoder: content, not
          just extra tokens)
Reported for all such targets and for a targeted subset (LoCoMo-style; Sun et al. 2021: far context helps few words):
targets whose English repeats a content word found in an older turn but not in the raw recent turns. The English of
earlier units only CHOOSES the subset; it never enters the model.
Plain Python (no torch), so the rules are unit-tested on their own.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval.analyses import STOP, lemma, words  # noqa: E402


def content_words(text):
    """English -> set of rough lemmas of content words (no stop words, longer than 2 letters)."""
    return {lemma(w[0]) for w in words(text or "") if w[0].lower() not in STOP and len(w[0]) > 2}


def has_older(item, raw):
    return len(item.get("history", [])) > raw


def drop_older(item, raw):
    return dict(item, history=item["history"][:raw])


def swap_older(items, raw, seed=0):
    """Each item keeps its own raw entries; its older entries come from a random item of ANOTHER video that has older
    entries (the swapped entries keep their own rel / dist). Items with no partner in another video keep their own."""
    rng = random.Random(seed)
    pool = [it for it in items if has_older(it, raw)]
    out = []
    for it in items:
        others = [o for o in pool if o["video"] != it["video"]]
        if not others or not has_older(it, raw):
            out.append(dict(it))
            continue
        o = rng.choice(others)
        out.append(dict(it, history=it["history"][:raw] + o["history"][raw:], memory_from="older_swapped"))
    return out


def far_repeat(item, texts, raw):
    """True if the target's English repeats a content word that appears in an older entry but in none of the raw
    recent entries. texts: unit id -> English (the lists' *_units.csv)."""
    if not has_older(item, raw):
        return False
    words_of = lambda entries: set().union(set(), *[content_words(texts.get(u, "")) for h in entries for u in h["units"]])
    near, far = words_of(item["history"][:raw]), words_of(item["history"][raw:])
    return bool((content_words(item["text"]) & far) - near)


def older_sets(items, raw, texts=None, seed=0):
    """-> {name: [items]} for the gap checks: older_own / older_drop / older_swap (all targets with older entries) and,
    with texts, far_own / far_drop / far_swap (the targeted subset). Empty sets are left out."""
    older = [it for it in items if has_older(it, raw)]
    out = {}
    if older:
        out.update(older_own=older, older_drop=[drop_older(it, raw) for it in older],
                   older_swap=swap_older(older, raw, seed))
    far = [it for it in older if texts is not None and far_repeat(it, texts, raw)]
    if far:
        out.update(far_own=far, far_drop=[drop_older(it, raw) for it in far], far_swap=swap_older(far, raw, seed))
    return out


def gaps(nll):
    """{set name: mean NLL} -> {older_gap, older_swap_gap, far_gap, far_swap_gap} (positive = the older turns help)."""
    out = {}
    for pre, name in (("older", "older"), ("far", "far")):
        if f"{pre}_own" in nll:
            out[f"{name}_gap"] = nll[f"{pre}_drop"] - nll[f"{pre}_own"]
            out[f"{name}_swap_gap"] = nll[f"{pre}_swap"] - nll[f"{pre}_own"]
    return out
