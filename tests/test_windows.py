import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval.windows import cut_points, even_cuts, wrist_motion  # noqa: E402


def body_with_pauses(T, fps, pauses, rng):
    """Wrists move fast except during the given (start_s, end_s) pauses."""
    b = np.zeros((T, 7, 2))
    b[:, :, 1] = 0.0
    walk = np.cumsum(rng.normal(scale=0.05, size=(T, 2, 2)), axis=0)
    for s, e in pauses:
        a, z = int(s * fps), int(e * fps)
        walk[a:z] = walk[a]
    b[:, 5:7] = walk
    return b.reshape(T, 14)


def test_cuts_fall_in_pauses_and_pieces_are_short_enough():
    rng = np.random.default_rng(0)
    fps, T = 30, 30 * 75                                          # a 75 s unit
    m = wrist_motion(body_with_pauses(T, fps, [(22, 23), (48, 49.5)], rng), fps)
    p = cut_points(m, fps, window=30, min_piece=5)
    assert p[0][0] == 0 and p[-1][1] == T and all(a[1] == b[0] for a, b in zip(p, p[1:]))
    assert all((e - s) <= 30 * fps for s, e, _ in p)
    cuts = [e / fps for _, e, _ in p[:-1]]
    assert len(cuts) == 2 and 22 <= cuts[0] <= 23.3 and 48 <= cuts[1] <= 49.8 and not any(f for *_, f in p)


def test_no_pause_in_reach_is_forced_and_short_units_stay_whole():
    rng = np.random.default_rng(1)
    fps = 30
    m = wrist_motion(body_with_pauses(30 * 50, fps, [(2, 3)], rng), fps)     # only pause too early to use
    p = cut_points(m, fps, window=30, min_piece=5)
    assert len(p) >= 2 and all(f for *_, f in p[:-1]) and all((e - s) <= 30 * fps for s, e, _ in p)
    assert cut_points(np.ones(300), fps) == [(0, 300, False)]


def test_lowered_hands_count_as_rest_and_missing_frames_are_safe():
    fps = 30
    b = np.zeros((90, 7, 2))
    b[:, 5:7] = np.random.default_rng(2).normal(size=(90, 2, 2))
    b[30:60, 5:7, 1] = 0.9                                         # both wrists below the signing space
    b[70:75] = -9999
    m = wrist_motion(b, fps)
    assert (m[35:55] == 0).all() and np.isfinite(m).all()


def test_even_cuts():
    assert even_cuts(1800, 30, 30) == [(0, 900, True), (900, 1800, False)]
    assert even_cuts(600, 30, 30) == [(0, 600, False)]


def test_short_window_still_cuts():
    p = cut_points(np.ones(100), 10, window=2, min_piece=5)
    assert p[-1][1] == 100 and all(e - s <= 20 for s, e, _ in p)
