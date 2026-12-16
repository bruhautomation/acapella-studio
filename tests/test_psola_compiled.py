"""The compiled PSOLA kernels must produce the same audio as the Python reference, and run without
holding the interpreter lock (the reason they exist: the Python loops starved the audio callback)."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp import psola  # noqa: E402

pytestmark = pytest.mark.skipif(not psola._HAVE_NUMBA, reason="numba not installed")
SR = 44100


def _voice(seconds=3.0):
    t = np.arange(int(SR * seconds)) / SR
    f0 = 220 * 2 ** (0.3 * np.sin(2 * np.pi * 5.5 * t) / 12)  # vibrato
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = sum(np.sin(k * phase) / k for k in range(1, 8)).astype(np.float32) * 0.2
    y[int(SR * 1.2):int(SR * 1.5)] *= 0.05  # a quiet gap
    times = np.arange(0, seconds, 0.01)
    return y, times, np.interp(times, t, f0), np.ones_like(times, bool)


def _both(**kw):
    y, times, f0, voiced = _voice()
    fast = psola.process(y, SR, times, f0, voiced, **kw)
    psola._HAVE_NUMBA = False
    try:
        ref = psola.process(y, SR, times, f0, voiced, **kw)
    finally:
        psola._HAVE_NUMBA = True
    return fast, ref


@pytest.mark.parametrize("kw", [
    {},
    {"pitch_ratio_times": np.array([0.0, 1.0, 3.0]), "pitch_ratio": np.array([1.0, 1.06, 0.94])},
    {"time_map": psola.TimeMap(np.array([0.0, 1.0, 3.5]), np.array([0.0, 0.8, 3.0]))},
])
def test_compiled_matches_reference(kw):
    fast, ref = _both(**kw)
    assert fast.shape == ref.shape
    assert np.max(np.abs(fast - ref)) < 1e-6


def test_formant_shift_still_works_through_the_reference_path():
    fast, ref = _both(formant_semitones=2.0)
    assert np.array_equal(fast, ref)


@pytest.mark.bench  # timing: machine-dependent, run with `pytest -m bench` (see docs/development.md)
def test_the_kernel_is_fast_and_does_not_hold_the_interpreter_lock():
    """The kernel itself must run without the interpreter lock: two renders on two threads then
    overlap (a lock-holding loop would serialise them), which is what keeps the audio callback --
    another thread needing that lock every few milliseconds -- running while corrections render."""
    y, times, f0, voiced = _voice(20.0)
    marks_args = psola.period_curve(y.size, SR, times, f0, voiced)
    marks = psola.find_pitch_marks(y, SR, marks_args)
    kw = dict(pitch_ratio_times=np.array([0.0, 20.0]), pitch_ratio=np.array([1.05, 1.05]))
    psola.synthesize(y[:SR], SR, marks[marks < SR], marks_args[:SR], **kw)  # compile once

    def one():
        psola.synthesize(y, SR, marks, marks_args, **kw)

    t0 = time.perf_counter()
    one()
    single = time.perf_counter() - t0
    assert single < 2.0, f"20 s of audio took {single:.2f} s"

    threads = [threading.Thread(target=one) for _ in range(2)]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    both = time.perf_counter() - t0
    # Serialised (lock held) would be ~2x single; overlapping is well under. Generous for a loaded machine.
    assert both < single * 1.8 + 0.05, f"two renders took {both:.2f} s vs {single:.2f} s for one"
