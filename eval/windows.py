"""Cut long test units at pauses (decision 2026-12-12): units over 30 s -> pieces of at most 30 s, cut where the hands
rest. No ASL knowledge needed (rule 6): a pause = both wrists nearly still, or both lowered below the signing space
(low2025handson; moryossef2023linguistically; bull2020automatic).

Wrists come from SHuBERT's body features (body_feats/ID_pose.npy, per frame: nose, shoulders, elbows, wrists, (x, y)
normalised to the signing space; missing frames -9999), so nothing new has to be extracted.

cut_points(motion, fps, window, min_piece): from the start, look between start + min_piece and start + window. If there
are pause frames (motion < pause_frac x the unit's median motion), cut at the LATEST one (fewer, longer pieces);
otherwise cut at the quietest frame and mark the cut as forced. Repeat. Every piece is <= window. The evaluation
reports how many cuts were forced.
"""
import numpy as np

WRISTS = (5, 6)          # indices of left/right wrist among the 7 points


def wrist_motion(body, fps, smooth_s=0.3, low_y=0.5):
    """body (T, 14) or (T, 7, 2) -> per-frame motion score (lower = more at rest).
    Speed of the faster wrist (signing-space units per second), smoothed; 0 where both wrists are below the signing
    space (hands lowered). Missing frames get the median motion."""
    b = np.asarray(body, dtype=np.float64).reshape(len(body), 7, 2)
    w = b[:, WRISTS]                                          # (T, 2, 2)
    missing = (w <= -9000).any(axis=(1, 2))
    if len(w) < 2:
        return np.zeros(len(w))
    sp = np.linalg.norm(np.diff(w, axis=0), axis=2).max(axis=1) * fps
    sp = np.concatenate([[sp[0]], sp])
    bad = missing | np.concatenate([[False], missing[:-1]])
    if (~bad).any():
        sp[bad] = np.median(sp[~bad])
    k = max(1, int(round(smooth_s * fps)))
    sp = np.convolve(sp, np.ones(k) / k, mode="same")
    lowered = (w[:, :, 1] > low_y).all(axis=1) & ~missing
    sp[lowered] = 0.0
    return sp


def cut_points(motion, fps, window=30.0, min_piece=5.0, pause_frac=0.3):
    """-> list of (start_frame, end_frame, forced) pieces covering all frames."""
    T = len(motion)
    W = int(window * fps)
    M = min(int(min_piece * fps), W // 2)                    # a minimum piece never longer than half the window
    thr = pause_frac * np.median(motion) if T else 0.0
    pieces, s = [], 0
    while T - s > W:
        lo, hi = s + M, min(s + W, T - 1)
        seg = motion[lo:hi + 1]
        rest = np.flatnonzero(seg < thr)
        forced = len(rest) == 0
        c = lo + (int(rest[-1]) if not forced else int(np.argmin(seg)))
        pieces.append((s, c, forced))
        s = c
    pieces.append((s, T, False))
    return pieces


def even_cuts(T, fps, window=30.0):
    """Fallback without body features: equal pieces of at most `window` seconds (all counted as forced)."""
    n = int(np.ceil(T / (window * fps))) if T else 1
    edges = np.linspace(0, T, n + 1).round().astype(int)
    return [(int(a), int(b), n > 1 and i < n - 1) for i, (a, b) in enumerate(zip(edges, edges[1:]))]
