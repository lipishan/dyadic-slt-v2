"""eval/retrieval_check.py (user 2026-12-21): retrieval of older turns judged on the English, before any training."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval.retrieval_check import check, random_hit, windows  # noqa: E402


def test_random_hit_is_the_exact_chance():
    assert random_hit(5, 0, 2) == 0.0 and random_hit(3, 2, 2) == 1.0
    assert math.isclose(random_hit(4, 1, 2), 0.5)                      # 1 - C(3,2)/C(4,2) = 1 - 3/6
    assert math.isclose(random_hit(10, 2, 1), 0.2)


def test_windows_cover_every_frame():
    x = np.arange(10, dtype=np.float32)[:, None]
    w = windows(x, 4)                                                  # [0..3], [4..9] (last takes the rest)
    assert w.shape == (2, 1) and w[0, 0] == 1.5 and w[1, 0] == 6.5


def _item(hist, text="we visit paris"):
    return dict(id="T", video="V", signer="A", text=text, parts=["T"], history=hist)


def test_retrieval_finds_the_matching_older_turn_and_signer_mean_is_removed():
    rng = np.random.default_rng(0)
    d = 16
    sign = rng.normal(size=d)
    feats = {"T": np.tile(sign, (30, 1)) + 0.01 * rng.normal(size=(30, d))}
    texts = {"n1": "hello", "n2": "yes", "o1": "the news", "o2": "my trip to paris", "o3": "good day", "o4": "thank you"}
    for u in texts:
        feats[u] = rng.normal(size=(30, d))
    feats["o2"] = np.tile(sign, (30, 1)) + 0.01 * rng.normal(size=(30, d))      # o2 looks like the clip and says "paris"
    hist = [dict(units=[u], rel=r, signer=s) for u, r, s in
            (("n1", "partner", "B"), ("n2", "self", "A"), ("o1", "partner", "B"), ("o2", "self", "A"),
             ("o3", "partner", "B"), ("o4", "self", "A"))]
    res = check([_item(hist)], texts, feats, raw=2, k=1, window=10, progress=False)
    assert res["with_older"] == 1 and res["possible"] == 1
    assert res["hit_rate"]["retrieve-turn"] == 1.0 and res["hit_rate"]["retrieve-window"] == 1.0
    assert math.isclose(res["hit_rate"]["random"], 0.25) and res["hit_rate"]["recency"] == 0.0   # o1 is not a hit
    assert res["self_share_of_older_turns"] == 0.5
    # a word the raw nearest turns already hold is not a hit: only "paris" is new here
    texts2 = dict(texts, n1="paris")
    assert check([_item(hist)], texts2, feats, raw=2, k=1, progress=False)["possible"] == 0
    # signer mean: the hit turn is the PARTNER's; everything signer A signs shares a big offset, so plain similarity
    # picks A's own turn (o4); after subtracting each signer's mean the partner's matching turn wins again
    hist4 = [dict(units=[u], rel=r, signer=s) for u, r, s in
             (("n1", "partner", "B"), ("n2", "self", "A"), ("o1", "partner", "B"), ("o2", "partner", "B"),
              ("o3", "partner", "B"), ("o4", "self", "A"))]
    off = 50 * rng.normal(size=d)
    feats4 = {u: x + (off if u in ("T", "o4", "n2") else 0) for u, x in feats.items()}
    signer_of = {"T": "A", "o4": "A", "n2": "A", "n1": "B", "o1": "B", "o2": "B", "o3": "B"}
    for centring in ("split", "history"):         # split: each person's mean; history: each role's earlier turns
        r4 = check([_item(hist4)], texts, feats4, raw=2, k=1, signer_of=signer_of, progress=False, centring=centring)
        assert r4["hit_rate"]["retrieve-turn"] == 0.0 and r4["self_share_of_picks"]["retrieve-turn"] == 1.0
        assert r4["hit_rate"]["retrieve-turn-signer"] == 1.0
        assert r4["self_share_of_picks"]["retrieve-turn-signer"] == 0.0


def test_history_centring_uses_no_later_or_other_units():
    """The 'history' role means come only from the target's own history: changing a unit that is not in it (a later
    turn, another conversation) never changes the picks; with 'split' centring it can."""
    from eval.retrieval_check import pick
    rng = np.random.default_rng(3)
    d = 8
    units = ["T", "n1", "n2", "o1", "o2", "o3", "later"]
    feats = {u: rng.normal(size=(20, d)) for u in units}
    hist = [dict(units=[u], rel=r, signer=s) for u, r, s in
            (("n1", "partner", "B"), ("n2", "self", "A"), ("o1", "partner", "B"), ("o2", "self", "A"),
             ("o3", "partner", "B"))]
    item = _item(hist)
    older = hist[2:]
    base = pick(item, older, feats, {}, "retrieve-window-signer", 1, 5, "history")
    for shift in (100.0, -100.0):
        f2 = dict(feats, later=feats["later"] + shift)
        assert pick(item, older, f2, {}, "retrieve-window-signer", 1, 5, "history") == base


def test_bootstrap_interval_holds_the_mean():
    from eval.retrieval_check import METHODS, bootstrap
    names = METHODS + ["recency", "random"]
    pv = {v: [{m: float((i + j) % 2) for m in names} for i in range(4)] for j, v in enumerate("abcde")}
    ci, diff = bootstrap(pv, names)
    for m in names:
        assert ci[m][0] <= 0.5 <= ci[m][1]
    assert all(abs(v[0]) < 1e-12 for v in diff.values())             # every method equal -> differences 0


def test_rare_hits_count_only_words_rare_in_the_conversation():
    from eval.retrieval_check import video_word_counts
    rng = np.random.default_rng(1)
    d = 8
    feats = {u: rng.normal(size=(20, d)) for u in ("T", "n1", "n2", "o1", "o2")}
    texts = {"n1": "hello", "n2": "yes", "o1": "people think paris", "o2": "people think a lot"}
    hist = [dict(units=[u], rel="self", signer="A") for u in ("n1", "n2", "o1", "o2")]
    item = dict(id="T", video="V", signer="A", text="people think paris", parts=["T"], history=hist)
    rows = [dict(id=u, video="V", text=t) for u, t in texts.items()] + \
        [dict(id=f"x{i}", video="V", text="people think") for i in range(5)] + [dict(id="T", video="V", text=item["text"])]
    res = check([item], texts, feats, raw=2, k=1, word_counts=video_word_counts(rows), rare_max=3, progress=False)
    assert res["possible"] == 1 and res["rare"]["possible"] == 1        # "people"/"think" common; "paris" rare (o1)
    assert math.isclose(res["rare"]["hit_rate"]["random"], 0.5)        # 1 of the 2 older turns holds "paris"
