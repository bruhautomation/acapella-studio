"""Breath detection: the in-breaths between sung phrases.

A breath is unpitched, noise-like and broadband, quieter than the singing but well
above the room's floor, from about a tenth of a second to a second and a half long,
with most of its energy between ~0.7 and ~4 kHz. A sibilant ("s", "sh") is also
unpitched noise, but brighter (energy far above 4 kHz), shorter and glued to a word;
the analysis already marks those (ClipAnalysis.sibilants), and they are left alone.

Frames are 10 ms. Times are in the clip's own seconds (the base its notes use).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOP_SECONDS = 0.01
MIN_SECONDS = 0.12
MAX_SECONDS = 1.6


@dataclass
class Breath:
    start: float
    end: float
    level_db: float          # peak level of the breath (dBFS)
    score: float             # 0..1, how breath-like

    @property
    def key(self) -> str:
        return f"{self.start:.3f}"


def _frames(y: np.ndarray, sr: int):
    import librosa

    hop = max(1, int(round(sr * HOP_SECONDS)))
    n_fft = 2048 if sr > 32000 else 1024
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    level = 20.0 * np.log10(np.maximum(rms, 1e-7))
    spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    # Flatness over the band a breath lives in: a separated or gated stem has whole
    # empty regions of the spectrum, which drove a full-band flatness to zero.
    band = (freqs >= 300) & (freqs < 8000)
    flat = librosa.feature.spectral_flatness(S=np.sqrt(spec[band]) + 1e-9)[0]
    total = spec.sum(axis=0) + 1e-12
    mid = spec[(freqs >= 700) & (freqs < 4000)].sum(axis=0) / total
    high = spec[freqs >= 5000].sum(axis=0) / total
    low = spec[freqs < 300].sum(axis=0) / total
    n = min(len(level), len(flat), len(mid))
    return level[:n], flat[:n], mid[:n], high[:n], low[:n]


def _air(y: np.ndarray, sr: int):
    """The 1.5-8 kHz band, where a breath's noise stands out above other singers'
    bleed: its level (dB) and how noise-like it is (flatness), per frame."""
    import librosa

    hop = max(1, int(round(sr * HOP_SECONDS)))
    n_fft = 2048 if sr > 32000 else 1024
    spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freqs >= 1500) & (freqs < 8000)
    air = 10.0 * np.log10(spec[band].sum(axis=0) + 1e-12)
    air_flat = librosa.feature.spectral_flatness(S=np.sqrt(spec[band]) + 1e-9)[0]
    return air, air_flat


def detect(y: np.ndarray, sr: int, voiced_times: np.ndarray | None = None,
           voiced: np.ndarray | None = None,
           sibilants: list[tuple[float, float]] | None = None) -> list[Breath]:
    """Breaths in mono audio ``y``. ``voiced_times``/``voiced``: the pitch track's frame
    times and voiced flags (from the analysis), so a breath is never inside a note."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size < int(sr * MIN_SECONDS):
        return []
    level, flat, mid, high, low = _frames(y, sr)
    air, air_flat = _air(y, sr)
    n = min(len(level), len(air))
    level, flat, mid, high, low, air, air_flat = (x[:n] for x in (level, flat, mid, high, low, air, air_flat))
    times = np.arange(n) * HOP_SECONDS
    # Room floor and singing level, from the take itself (digital silence left out).
    live = level > -85.0
    floor = float(np.percentile(level[live], 5)) if np.any(live) else float(np.percentile(level, 8))
    if voiced_times is not None and voiced is not None and len(voiced_times):
        sung = np.interp(times, np.asarray(voiced_times, float), np.asarray(voiced, float)) > 0.5
        sung &= level > floor + 15.0          # the pitch track fills silences in: never "sung"
    else:
        sung = np.zeros(n, dtype=bool)
    voice = float(np.percentile(level[sung], 75)) if np.any(sung) else float(np.percentile(level, 90))
    # The singer's own voice is loud on their own mic; other singers' bleed is pitched
    # too but 20-35 dB down. Only the singer's own singing counts as "sung".
    sung &= level > voice - 18.0
    # Breath-like frames: above the floor, below the voice, noisy, mid-bright, not sung.
    # Judged in the 1.5-8 kHz band: a breath's noise rises well above that band's own
    # floor (measured on real takes: 7-23 dB, against at most 5 for other singers'
    # bleed and the room) and is noise-like there (flatness 0.1-0.25, bleed < 0.1).
    # The floor is measured where the singer is not singing (the room, other singers'
    # bleed): over all frames it landed on the singing's own quiet edges.
    quiet = (level > -85.0) & ~sung
    live_air = air[quiet] if np.count_nonzero(quiet) > 20 else air[level > -85.0] if np.any(level > -85.0) else air
    air_floor = float(np.percentile(live_air, 20))
    airy = air > air_floor + 8.0
    noisy = air_flat > 0.09
    not_too_loud = level < voice - 8.0
    candidate = airy & noisy & not_too_loud & ~sung
    # Close short gaps (a breath flickers), then take runs.
    candidate = _close(candidate, 4)
    runs = _runs(candidate)
    sib = sibilants or []
    out: list[Breath] = []
    for a, b in runs:
        start, end = a * HOP_SECONDS, b * HOP_SECONDS
        length = end - start
        if length < MIN_SECONDS or length > MAX_SECONDS:
            continue
        if any(min(end, s1) - max(start, s0) > 0.5 * length for s0, s1 in sib):
            continue                                 # a sibilant, not a breath
        seg = slice(a, b)
        if length < 0.2 and np.mean(high[seg]) > 0.55:
            continue                                 # short and very bright: an "s", not a breath
        # An in-breath leads into a phrase: singing follows within ~0.7 s. A consonant
        # at a phrase's end is followed by the rest instead.
        nxt = _next_voiced(sung, b)
        if nxt is None or (nxt - b) * HOP_SECONDS > 0.7:
            continue
        # A short burst glued to the note before it is that word's consonant.
        before = np.flatnonzero(sung[:a])
        if length < 0.25 and before.size and (a - before[-1]) * HOP_SECONDS < 0.12:
            continue
        # How breath-like: noisy, mid-heavy, quiet relative to the voice, near a phrase.
        nearby = _next_voiced(sung, b)
        score = float(np.clip(
            0.4 * np.clip(np.mean(air_flat[seg]) / 0.18, 0, 1)
            + 0.3 * np.clip((np.mean(air[seg]) - air_floor) / 12.0, 0, 1)
            + 0.15 * np.clip((voice - np.max(level[seg])) / 20.0, 0, 1)
            + 0.15 * (1.0 if nearby is not None and (nearby - b) * HOP_SECONDS < 0.8 else 0.0),
            0.0, 1.0))
        if score < 0.45:
            continue
        out.append(Breath(round(start, 3), round(end, 3), round(float(np.max(level[seg])), 1), round(score, 3)))
    return out


def _close(mask: np.ndarray, gap: int) -> np.ndarray:
    mask = mask.copy()
    idx = np.flatnonzero(mask)
    if idx.size < 2:
        return mask
    for i, j in zip(idx[:-1], idx[1:]):
        if 1 < j - i <= gap + 1:
            mask[i:j] = True
    return mask


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _next_voiced(sung: np.ndarray, frm: int) -> int | None:
    after = np.flatnonzero(sung[frm:])
    return int(frm + after[0]) if after.size else None


def score(found: list[tuple[float, float]], truth: list[tuple[float, float]],
          overlap: float = 0.3) -> tuple[float, float]:
    """(precision, recall): a detection counts when it covers at least ``overlap`` of a
    labelled breath (or the label covers that much of it)."""
    def hit(a, b):
        inter = min(a[1], b[1]) - max(a[0], b[0])
        return inter > 0 and inter >= overlap * min(a[1] - a[0], b[1] - b[0])
    tp_found = sum(1 for f in found if any(hit(f, t) for t in truth))
    tp_truth = sum(1 for t in truth if any(hit(f, t) for f in found))
    precision = tp_found / len(found) if found else 1.0
    recall = tp_truth / len(truth) if truth else 1.0
    return precision, recall
