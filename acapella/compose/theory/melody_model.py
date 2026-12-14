"""Which chord fits this beat of the melody? A small network learned from the Bach chorales.

The hand-set HMM scores each beat from the note on it alone. Bach chose his chords from the shape of the
line around the beat too -- where it came from, where it goes, whether a phrase ends here -- so this model
reads a window of the melody (four beats each side, on the beat and the half beat), its intervals, the place
in the bar and the phrase, and gives a probability for each triad class: 12 roots (relative to the tonic) x
{major, minor, diminished, augmented}. :func:`chords.solve` adds those log-probabilities to its emissions in
proportion to how classical the style is, so the Viterbi search (transitions, cadences, k-best alternatives)
is unchanged.

Trained offline (tools/learn_chord_tables.py, numpy only) on 300 chorales from the music21 corpus; 64 more,
listed in the weights file, are held out and never trained or tuned on. Inference is numpy only (a few ms per
song). The weights live in tables/bach_mlp.npz (an ensemble of small networks, float16).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

WINDOW = 4                      # beats of melody each side of the beat
BASES = ("", "m", "dim", "aug")
#: Chord qualities read as the triad they are built on (the classes the network predicts).
TO_BASE = {"": "", "m": "m", "dim": "dim", "aug": "aug", "7": "", "maj7": "", "m7": "m", "m7b5": "dim",
           "dim7": "dim", "sus4": "", "sus2": "", "5": "", "7sus4": "", "add9": "", "madd9": "m", "6": "",
           "m6": "m", "9": "", "m9": "m", "maj9": ""}
WEIGHTS = Path(__file__).with_name("tables") / "bach_mlp.npz"
_MODELS: list[dict] | None = None


def class_of(label: str | None) -> int:
    """The triad class (0..47) of a key-relative label "deg:quality"; -1 for none."""
    if not label:
        return -1
    deg, q = label.split(":", 1)
    return (int(deg) % 12) * 4 + BASES.index(TO_BASE.get(q, ""))


def phrase_beats(melody, n_beats: int) -> set[int]:
    """Beats on which a phrase ends: a note held two beats or more (and longer than most), or one followed
    by a rest of half a beat or more; the last beat always."""
    out = {n_beats - 1}
    if len(melody) < 2:
        return out
    durs = np.array([e - s for s, e, _p in melody])
    med = float(np.median(durs))
    for i, (s, e, _p) in enumerate(melody[:-1]):
        if melody[i + 1][0] - e >= 0.5 or (e - s >= max(2.0, 1.75 * med)):
            out.add(int(math.floor(s + 1e-6)))
    return out


def features(melody, tonic: int, mode: str, num: int, positions, n_beats: int, start: float = 0.0) -> np.ndarray:
    """(n_beats, F) features for the beats start, start+1, ... of ``melody`` [(start, end, pitch)].

    ``positions`` gives each beat's place in its bar (0 = the downbeat), ``num`` the beats per bar.
    """
    mel = sorted((float(s) - start, float(e) - start, int(p)) for s, e, p in melody)
    W = WINDOW
    if not mel:
        return np.zeros((n_beats, n_features()))
    st = np.array([m[0] for m in mel])
    en = np.array([m[1] for m in mel])
    pt = np.array([m[2] for m in mel])
    pc = (pt - tonic) % 12
    durs = en - st
    phrase = phrase_beats(mel, n_beats)
    grid = np.arange(-2 * W, 2 * n_beats + 2 * W + 2) / 2.0        # half beats
    idx = np.searchsorted(st, grid + 1e-6, side="right") - 1
    ci = np.clip(idx, 0, None)
    valid = (idx >= 0) & (grid < en[ci] - 1e-6)
    g_pc = np.where(valid, pc[ci], 12)
    g_pitch = np.where(valid, pt[ci], -1)
    g_on = valid & (np.abs(st[ci] - grid) < 1e-6)
    off = 2 * W
    mean_p = float(pt.mean())
    span = 2 * (2 * W + 1)
    beats = np.arange(n_beats)
    k0 = off + 2 * beats                                            # each beat's index in the half-beat grid
    window = g_pc[(2 * beats)[:, None] + np.arange(span)[None, :]]  # (n, span) pitch classes, 12 = silence
    onehot = np.eye(13)[window].reshape(n_beats, span * 13)
    onsets = g_on[(k0 - 2)[:, None] + np.arange(6)[None, :]].astype(float)
    p0 = g_pitch[k0]
    others = g_pitch[k0[:, None] + np.array([-4, -2, -1, 1, 2, 4, 3, -3])[None, :]]
    ivs = np.where((p0[:, None] >= 0) & (others >= 0), np.clip(others - p0[:, None], -12, 12) / 12, 0.0)
    dur = np.where(valid[k0], np.minimum(4.0, durs[ci[k0]]) / 4, 0.0)
    height = np.where(p0 >= 0, (p0 - mean_p) / 12, 0.0)
    pos = np.zeros((n_beats, 7))
    pos[beats, np.minimum(3, np.round(np.asarray(positions, float)[:n_beats]).astype(int) % max(1, num))] = 1
    pos[:, 4], pos[:, 5], pos[:, 6] = num == 3, mode == "minor", beats == 0
    ends = np.zeros(n_beats + 4, bool)
    for b in phrase:
        if 0 <= b < n_beats:
            ends[b + 2] = True
    ph = np.zeros((n_beats, 8))
    for j, o in enumerate((-2, -1, 0, 1, 2)):
        ph[:, j] = ends[beats + 2 + o]
    ph[:, 5], ph[:, 6], ph[:, 7] = beats == n_beats - 1, beats == n_beats - 2, beats == n_beats - 3
    rows = np.hstack([onehot, onsets, ivs, dur[:, None], height[:, None], pos, ph])
    return rows


def n_features() -> int:
    return 2 * (2 * WINDOW + 1) * 13 + 6 + 8 + 2 + 7 + 8


def forward(model: dict, X: np.ndarray) -> np.ndarray:
    """Log-probabilities (rows, 48) of one network."""
    H = np.maximum(0.0, X @ model["W1"] + model["b1"])
    Z = H @ model["W2"] + model["b2"]
    Z = Z - Z.max(axis=1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))


def models() -> list[dict]:
    global _MODELS
    if _MODELS is None:
        _MODELS = []
        if WEIGHTS.exists():
            with np.load(WEIGHTS) as z:
                count = int(z["count"])
                for i in range(count):
                    _MODELS.append({k: z[f"{k}_{i}"].astype(np.float64) for k in ("W1", "b1", "W2", "b2")})
    return _MODELS


def held_out() -> list[str]:
    if not WEIGHTS.exists():
        return []
    with np.load(WEIGHTS) as z:
        return [str(x) for x in z["held_out"]]


def class_logprobs(melody, tonic: int, mode: str, num: int, positions, n_beats: int,
                   start: float = 0.0) -> np.ndarray | None:
    """(n_beats, 48) log P(triad class | melody) averaged over the ensemble; None without weights."""
    ms = models()
    if not ms or n_beats <= 0:
        return None
    X = features(melody, tonic, mode, num, positions, n_beats, start)
    return np.mean([forward(m, X) for m in ms], axis=0)
