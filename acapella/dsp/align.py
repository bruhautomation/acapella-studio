"""Align a take to a reference take (VocAlign-style): where each sung onset should land.

The two performances are compared frame by frame (10 ms) on what they sound like --
log-mel timbre with its change (consonants, onsets), and loudness -- and matched with
dynamic time warping in overlapping windows (a long take never builds one huge cost
matrix). The match is read off at the clip's own onsets, smoothed, and capped, giving
anchors (take time -> where it should sound). Those go through the same warp the
timing correction uses (dsp/quantize.build_time_map), with a strength: 0 leaves the
take as sung, 1 lands every onset on the reference's.
"""
from __future__ import annotations

import numpy as np

HOP_SECONDS = 0.01
#: Windows of this long are matched separately, each against the reference around it.
CHUNK_SECONDS = 12.0
#: How far a window may look either side in the reference.
SEARCH_SECONDS = 1.5
#: An onset is never moved further than this (beyond it the match is not believable).
MAX_SHIFT_SECONDS = 2.5
#: The first, whole-take pass compares frames this far apart (then each window is
#: matched finely around that rough path: two performances may drift apart by seconds).
COARSE_HOP_SECONDS = 0.05
#: Silence added before and after both takes (see time_mapping).
PAD_SECONDS = 0.5
#: An anchor whose shift differs from the median of its neighbours (within the
#: window) by more than this is a mismatch and is left out.
OUTLIER_WINDOW_SECONDS = 2.5
OUTLIER_SECONDS = 0.15


def features(y: np.ndarray, sr: int) -> np.ndarray:
    """(frames, dims) per 10 ms: MFCC 1..19 and their deltas, plus onset strength."""
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop = max(1, int(round(sr * HOP_SECONDS)))
    if y.size < hop * 4:
        return np.zeros((0, 39), dtype=np.float32)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop, n_fft=2048)[1:]
    delta = librosa.feature.delta(mfcc, width=5)
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)[None, :]
    n = min(mfcc.shape[1], onset.shape[1])
    feats = np.vstack([mfcc[:, :n], delta[:, :n] * 2.0, onset[:, :n] / (onset.max() + 1e-9) * 6.0]).T
    # Per-dimension standardisation, so loud passages do not dominate the match.
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6)
    return feats.astype(np.float32)


def _dtw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The warping path between feature runs a (rows) and b (cols): (k, 2) indices."""
    import librosa

    _cost, path = librosa.sequence.dtw(X=a.T, Y=b.T, metric="cosine",
                                       step_sizes_sigma=np.array([[1, 1], [1, 0], [0, 1]]))
    return path[::-1]


def time_mapping(clip_y: np.ndarray, ref_y: np.ndarray, sr: int, ref_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """For clip times (s, from the clip's start) the matching reference times (s, from the
    reference audio's start, minus ``ref_offset``: i.e. in the clip's time base when the
    reference audio begins ``ref_offset`` seconds before the clip). Monotonic arrays."""
    # The same half second of silence before and after both: a warping path has to
    # start at both first frames, and without room there the first onset could not
    # map earlier than the reference's start (it was pulled to the edge).
    pad = np.zeros(int(sr * PAD_SECONDS), dtype=np.float32)
    clip_y = np.concatenate([pad, np.asarray(clip_y, dtype=np.float32).reshape(-1), pad])
    ref_y = np.concatenate([pad, np.asarray(ref_y, dtype=np.float32).reshape(-1), pad])
    fa, fb = features(clip_y, sr), features(ref_y, sr)
    # Silence has no features at all (every frame is zero), and nothing can be matched to it.
    if len(fa) < 4 or len(fb) < 4 or not fa.any() or not fb.any():
        return np.array([0.0]), np.array([0.0])
    offset_frames = int(round(ref_offset / HOP_SECONDS))
    chunk = int(CHUNK_SECONDS / HOP_SECONDS)
    reach = int(SEARCH_SECONDS / HOP_SECONDS)
    # Rough path over the whole take: where each part of the clip is in the reference.
    k = int(round(COARSE_HOP_SECONDS / HOP_SECONDS))
    ca = fa[: len(fa) // k * k].reshape(-1, k, fa.shape[1]).mean(axis=1) if len(fa) >= k else fa
    cb = fb[: len(fb) // k * k].reshape(-1, k, fb.shape[1]).mean(axis=1) if len(fb) >= k else fb
    coarse = _dtw(ca, cb) * k if len(ca) > 1 and len(cb) > 1 else np.array([[0, offset_frames]])
    cx, cy = coarse[:, 0].astype(float), coarse[:, 1].astype(float)
    xs, ys = [], []
    start = 0
    while start < len(fa):
        stop = min(len(fa), start + chunk)
        # Where the rough path puts this span in the reference, widened.
        lo = max(0, int(np.interp(start, cx, cy)) - reach)
        hi = min(len(fb), int(np.interp(stop, cx, cy)) + reach)
        if hi - lo < 4:
            break
        path = _dtw(fa[start:stop], fb[lo:hi])
        # Keep the middle of each window (its edges are where the warp is least sure).
        keep = path
        if start > 0:
            keep = keep[keep[:, 0] >= min(chunk // 8, (stop - start) // 4)]
        xs.append(keep[:, 0] + start)
        ys.append(keep[:, 1] + lo)
        if stop >= len(fa):
            break
        start = stop - chunk // 8                 # windows overlap a little
    x = np.concatenate(xs).astype(float) * HOP_SECONDS - PAD_SECONDS
    y = np.concatenate(ys).astype(float) * HOP_SECONDS - PAD_SECONDS - ref_offset
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    # One reference time per clip frame (the mean of the path's run), then monotonic.
    ux, inv = np.unique(np.round(x, 4), return_inverse=True)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    uy = np.maximum.accumulate(uy)
    return ux, uy


def anchors_for(onsets: np.ndarray, clip_times: np.ndarray, ref_times: np.ndarray,
                duration: float) -> list[list[float]]:
    """[[onset, where it should be], ...] in the clip's time, smoothed and capped."""
    onsets = np.asarray([t for t in np.sort(np.asarray(onsets, dtype=float)) if 0.0 <= t < duration])
    if onsets.size == 0 or clip_times.size < 2:
        return []
    target = np.interp(onsets, clip_times, ref_times)
    shift = target - onsets
    # Two performances drift apart smoothly; an anchor far off its neighbours' shift
    # is a mismatch (a rest full of other singers' bleed, a consonant taken for a
    # breath), not a feature: it is dropped, and the warp follows the neighbours.
    keep = np.ones(shift.size, dtype=bool)
    for i, t in enumerate(onsets):
        near = np.abs(onsets - t) <= OUTLIER_WINDOW_SECONDS
        if near.sum() >= 3 and abs(shift[i] - np.median(shift[near])) > OUTLIER_SECONDS:
            keep[i] = False
    onsets, shift = onsets[keep], np.clip(shift[keep], -MAX_SHIFT_SECONDS, MAX_SHIFT_SECONDS)
    return [[round(float(t), 5), round(float(t + s), 5)] for t, s in zip(onsets, shift)]


def onset_error(onsets: np.ndarray, truth: np.ndarray) -> float:
    """Mean distance (s) from each onset to the nearest true one."""
    onsets, truth = np.asarray(onsets, float), np.asarray(truth, float)
    if onsets.size == 0 or truth.size == 0:
        return float("nan")
    return float(np.mean([np.min(np.abs(truth - t)) for t in onsets]))
