"""Pitch-preserving time stretch along a piecewise-linear map (audio follows tempo).

Rubber Band, as bundled in pedalboard (``pedalboard.time_stretch``), in its
high-quality mode with formants preserved -- the library DAWs use for vocals.
Each stretch between two bend points of the map is a constant ratio. Pieces are
stretched on their own, with some audio either side as context, and joined with
short crossfades, so every bend point lands on its exact sample (one long
variable-rate pass drifts by tens of milliseconds over a song).

Falls back to the PSOLA stretcher (acapella/dsp/psola.py) if pedalboard cannot
be imported.
"""
from __future__ import annotations

import numpy as np

#: Audio either side of a piece that is stretched with it and then cut away, so
#: the stretcher is warmed up at the join (seconds of input).
CONTEXT = 0.25
#: Crossfade between neighbouring pieces (seconds of output).
XFADE = 0.012
#: Ratios this close to 1 are copied, not stretched.
UNITY = 1e-4
#: Longest piece stretched in one go (seconds of input). Rubber Band's own timing
#: wanders by a few ms over several seconds; cutting there bounds it.
MAX_PIECE = 2.0


def _rubberband(audio: np.ndarray, sr: int, speed: float) -> np.ndarray:
    from pedalboard import time_stretch

    out = time_stretch(np.asarray(audio, dtype=np.float32)[None, :], float(sr),
                       stretch_factor=float(speed), high_quality=True,
                       transient_mode="mixed", preserve_formants=True)
    return np.asarray(out[0], dtype=np.float32)


def available() -> bool:
    try:
        from pedalboard import time_stretch  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def stretch(audio: np.ndarray, sr: int, inputs, outputs) -> np.ndarray:
    """``audio`` (mono, starting at input 0) so input time ``inputs[i]`` plays at
    ``outputs[i]`` (seconds). Returns audio ``outputs[-1]`` seconds long."""
    audio = np.asarray(audio, dtype=np.float32)
    ins = np.asarray(inputs, dtype=np.float64)
    outs = np.asarray(outputs, dtype=np.float64)
    total = int(round(outs[-1] * sr))
    if audio.size == 0 or total <= 0:
        return np.zeros(max(0, total), dtype=np.float32)
    if not available():
        from . import psola

        tm = psola.TimeMap(output_times=outs, input_times=ins).sanitise()
        f0_t = np.arange(0, audio.size / sr, 0.01)
        return np.asarray(psola.process(audio, sr, f0_t, np.zeros_like(f0_t), np.zeros(f0_t.size, bool),
                                        time_map=tm, output_duration=outs[-1]), dtype=np.float32)[:total]

    # Long straight stretches are cut into pieces of at most MAX_PIECE.
    ni, no = [float(ins[0])], [float(outs[0])]
    for k in range(len(ins) - 1):
        parts = max(1, int(np.ceil((ins[k + 1] - ins[k]) / MAX_PIECE)))
        for j in range(1, parts + 1):
            ni.append(ins[k] + (ins[k + 1] - ins[k]) * j / parts)
            no.append(outs[k] + (outs[k + 1] - outs[k]) * j / parts)
    ins, outs = np.array(ni), np.array(no)

    out = np.zeros(total, dtype=np.float32)
    weight = np.zeros(total, dtype=np.float32)
    xf = int(round(XFADE * sr))
    for k in range(len(ins) - 1):
        i0, i1, o0, o1 = ins[k], ins[k + 1], outs[k], outs[k + 1]
        if o1 - o0 <= 1e-6 or i1 - i0 <= 1e-6:
            continue
        speed = (i1 - i0) / (o1 - o0)
        # The piece and its context, in input samples.
        c0, c1 = max(0.0, i0 - CONTEXT), min(audio.size / sr, i1 + CONTEXT)
        a0, a1 = int(round(c0 * sr)), int(round(c1 * sr))
        chunk = audio[a0:a1]
        if chunk.size == 0:
            continue
        piece = chunk.copy() if abs(speed - 1.0) < UNITY else _rubberband(chunk, sr, speed)
        # Output sample of the chunk's first input sample: stretched by 1/speed.
        lead = (i0 - a0 / sr) / speed                       # seconds of output before o0
        want0 = int(round(o0 * sr)) - (xf // 2 if k > 0 else 0)
        want1 = int(round(o1 * sr)) + (xf // 2 if k < len(ins) - 2 else 0)
        want0, want1 = max(0, want0), min(total, want1)
        src0 = int(round(lead * sr)) + (want0 - int(round(o0 * sr)))
        n = want1 - want0
        if n <= 0:
            continue
        seg = np.zeros(n, dtype=np.float32)
        lo = max(0, src0)
        hi = min(piece.size, src0 + n)
        if hi > lo:
            seg[lo - src0:hi - src0] = piece[lo:hi]
        w = np.ones(n, dtype=np.float32)
        if k > 0 and xf > 0:
            m = min(n, xf)
            w[:m] = np.linspace(0.0, 1.0, m, endpoint=False, dtype=np.float32)
        if k < len(ins) - 2 and xf > 0:
            m = min(n, xf)
            w[n - m:] *= np.linspace(1.0, 0.0, m, endpoint=False, dtype=np.float32)
        out[want0:want1] += seg * w
        weight[want0:want1] += w
    # Linear crossfades already sum to one; divide only where a piece is missing an
    # overlapping partner (the very edges), never by zero.
    fix = (weight > 1e-3) & (np.abs(weight - 1.0) > 1e-3)
    out[fix] /= weight[fix]
    return out
