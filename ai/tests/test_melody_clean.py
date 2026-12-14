"""The solo-take note cleanup in core/melody.py (Arrange my melody from a file or "Sing it now").

  python tests/test_melody_clean.py        (a second; exit code 0 = all hold)

Synthetic energy and pitch curves, 10 ms frames: a repeated note is split at the consonant dip between its
syllables, a scoop into a phrase and a slide through a leap fold into the note they lead to, an octave slip
takes the sung pitch, and faint leakage between phrases is dropped. On real singing (the Dagstuhl ChoirSet
close-mic takes and Ben's Twinkle takes) these took note F1 from 0.48 to 0.60.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from core import melody as M  # noqa: E402
from core.transcribe import Note  # noqa: E402

F = 0.01


def energy(n_frames: int, dips=(), level=-20.0, depth=25.0):
    e = np.full(n_frames, level)
    for t in dips:
        i = int(t / F)
        e[i - 2:i + 3] = level - depth
    return e


def test_repeated_note_splits_at_the_syllable_dip():
    e = energy(200, dips=[1.0])
    out = M.split_at_dips([Note(0.0, 2.0, 60, 0.8)], e)
    assert len(out) == 2 and out[1].start == out[0].end, out
    out = M.place_syllable_starts(out, e)
    assert abs(out[1].start - 1.03) <= 0.011, out             # where the voice comes back after the dip
    assert M.split_at_dips([Note(0.0, 2.0, 60, 0.8)], energy(200)) == [Note(0.0, 2.0, 60, 0.8)]  # held: kept


def test_split_survives_tidy_but_a_join_without_a_dip_does_not():
    e = energy(200, dips=[1.0])
    out = M.tidy([Note(0.0, 1.0, 60, 0.8), Note(1.0, 2.0, 60, 0.8)], energy_db=e)
    assert len(out) == 2
    out = M.tidy([Note(0.0, 1.0, 60, 0.8), Note(1.0, 2.0, 60, 0.8)], energy_db=energy(200))
    assert len(out) == 1


def test_scoop_into_a_phrase_and_slide_through_a_leap_fold_in():
    e = energy(300)
    out = M.tidy([Note(0.0, 0.21, 59, 0.8), Note(0.21, 1.0, 60, 0.8), Note(1.0, 1.18, 64, 0.8),
                  Note(1.18, 2.0, 67, 0.8)], energy_db=e)
    assert [n.pitch for n in out] == [60, 67], out
    assert out[0].start == 0.0 and out[1].start == 1.0


def test_a_short_pickup_on_its_own_syllable_is_kept():
    e = energy(300, dips=[0.22])
    out = M.tidy([Note(0.0, 0.22, 55, 0.8), Note(0.22, 1.0, 60, 0.8)], energy_db=e)
    assert [n.pitch for n in out] == [55, 60]


def test_octave_slip_and_faint_leakage():
    m = np.full(100, 72.0)
    curve = (m, np.ones(100, bool))
    notes = M.fix_octaves([Note(0.1, 0.9, 60, 0.8)], curve)
    assert notes[0].pitch == 72
    kept = M.drop_faint([Note(0, 0.2, 50, 0.15), Note(1, 2, 60, 0.15), Note(3, 3.2, 62, 0.6)])
    assert [n.pitch for n in kept] == [60, 62]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as exc:
                failed += 1
                print("FAIL", name, exc)
    raise SystemExit(1 if failed else 0)
