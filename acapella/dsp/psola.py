"""Time-domain PSOLA: one engine for pitch correction *and* quantization.

PSOLA cuts the signal into overlapping grains centred on glottal pulses and
re-lays them on a new time grid. Changing the *spacing* of the grains changes
the pitch while leaving each grain's spectrum -- and therefore the formants,
and therefore the singer's identity -- untouched. Choosing *which* grain to lay
down at each output instant changes the timing. So a single pass takes both a
pitch-ratio curve and a time map, and quantization is free.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, resample, sosfiltfilt

#: Grain search/placement guards.
MIN_PERIOD_HZ = 55.0
MAX_PERIOD_HZ = 1200.0
UNVOICED_HZ = 180.0             # nominal grain rate where there is no pitch


@dataclass
class TimeMap:
    """Monotonic output-time -> input-time mapping, in seconds."""

    output_times: np.ndarray
    input_times: np.ndarray

    @classmethod
    def identity(cls, duration: float) -> "TimeMap":
        pts = np.array([0.0, max(duration, 1e-6)])
        return cls(pts, pts.copy())

    @property
    def output_duration(self) -> float:
        return float(self.output_times[-1]) if self.output_times.size else 0.0

    def to_input(self, out_t: np.ndarray | float) -> np.ndarray:
        return np.interp(
            np.asarray(out_t, dtype=float), self.output_times, self.input_times
        )

    def to_output(self, in_t: np.ndarray | float) -> np.ndarray:
        return np.interp(
            np.asarray(in_t, dtype=float), self.input_times, self.output_times
        )

    def sanitise(self) -> "TimeMap":
        """Force strict monotonicity so the mapping can never run backwards."""
        o = np.asarray(self.output_times, dtype=float)
        i = np.asarray(self.input_times, dtype=float)
        order = np.argsort(o, kind="stable")
        o, i = o[order], i[order]
        i = np.maximum.accumulate(i)
        keep = np.concatenate([[True], np.diff(o) > 1e-9])
        return TimeMap(o[keep], i[keep])


_WINDOW_CACHE: dict[int, np.ndarray] = {}


def _hann(n: int) -> np.ndarray:
    win = _WINDOW_CACHE.get(n)
    if win is None:
        win = np.hanning(n).astype(np.float32)
        if len(_WINDOW_CACHE) > 512:
            _WINDOW_CACHE.clear()
        _WINDOW_CACHE[n] = win
    return win


def _lowpass(y: np.ndarray, sr: int, cutoff: float = 900.0) -> np.ndarray:
    """Filter used only to make glottal pulses easy to find."""
    nyq = sr * 0.5
    wn = min(0.99, cutoff / nyq)
    if wn <= 0 or y.size < 32:
        return y
    sos = butter(2, wn, btype="low", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def period_curve(
    n_samples: int,
    sr: int,
    f0_times: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray | None = None,
) -> np.ndarray:
    """Local pitch period, in samples, for every input sample."""
    t = np.arange(n_samples, dtype=np.float64) / sr
    hz = np.asarray(f0_hz, dtype=float).copy()
    finite = np.isfinite(hz) & (hz > 0)
    if voiced is not None:
        finite &= np.asarray(voiced, dtype=bool)
    if not finite.any():
        return np.full(n_samples, sr / UNVOICED_HZ, dtype=np.float64)

    times = np.asarray(f0_times, dtype=float)
    hz_i = np.interp(t, times[finite], hz[finite])
    hz_i = np.clip(hz_i, MIN_PERIOD_HZ, MAX_PERIOD_HZ)
    return sr / hz_i


# ---------------------------------------------------------------------------
# Compiled kernels
# ---------------------------------------------------------------------------
# The two loops below run once per glottal pulse -- hundreds of times per second
# of audio, so around 600,000 iterations for five four-minute parts. As plain
# Python they held the interpreter lock almost continuously while a correction
# rendered, and the audio callback (which needs that lock for every block)
# missed its deadline: playback crackled and stuttered more the more parts were
# tuned, and a slider drag, which restarts the render on every step, made it
# continuous. Compiled with numba and ``nogil=True`` they run as native code,
# many times faster, without holding the lock at all. They mirror the Python
# versions line for line -- including Python's round-half-to-even and the exact
# np.hanning windows, passed in from a precomputed table -- so the output is
# the same; the Python versions remain as the reference and the fallback.
try:  # numba arrives with librosa
    from numba import njit as _njit

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - fallback path
    _HAVE_NUMBA = False


if _HAVE_NUMBA:
    @_njit(cache=True, nogil=True)
    def _marks_kernel(low, periods, voiced, has_voiced):  # pragma: no cover - compiled
        n = low.shape[0]
        out = np.empty(n // 2 + 16, dtype=np.int64)
        count = 0
        pos = periods[0]
        while pos < n - 1:
            idx = int(pos)
            period = periods[min(idx, n - 1)]
            can_refine = (not has_voiced) or (idx < voiced.shape[0] and voiced[idx])
            if can_refine:
                half = max(2, int(period * 0.35))
                lo = max(0, idx - half)
                hi = min(n, idx + half + 1)
                if hi > lo:
                    best = lo
                    val = low[lo]
                    for j in range(lo + 1, hi):
                        if low[j] > val:
                            val = low[j]
                            best = j
                    idx = best
            if count > 0 and idx <= out[count - 1]:
                idx = out[count - 1] + max(2, int(period * 0.5))
                if idx >= n:
                    break
            if count >= out.shape[0]:
                grown = np.empty(out.shape[0] * 2, dtype=np.int64)
                grown[:count] = out[:count]
                out = grown
            out[count] = idx
            count += 1
            pos = idx + periods[min(idx, n - 1)]
        return out[:count].copy()

    @_njit(cache=True, nogil=True)
    def _synth_kernel(y, sr, marks, periods, out_len, pad, map_out, map_in,
                      have_ratio, ratio_t, ratio_v, win_flat, win_offset):  # pragma: no cover
        n = y.shape[0]
        acc = np.zeros(out_len + 2 * pad, dtype=np.float32)
        norm = np.zeros(out_len + 2 * pad, dtype=np.float32)
        m = marks.shape[0]
        out_pos = 0.0
        guard = 0
        max_grains = out_len // 8 + 1024
        while out_pos < out_len and guard < max_grains:
            guard += 1
            in_time = np.interp(out_pos / sr, map_out, map_in)
            if in_time < 0.0:
                out_pos += periods[0]
                continue
            v = in_time * sr
            if v < 0.0:
                v = 0.0
            if v > n - 1:
                v = float(n - 1)
            in_pos = int(v)
            k = np.searchsorted(marks, in_pos)
            if k >= m:
                k = m - 1
            elif k > 0 and abs(marks[k - 1] - in_pos) < abs(marks[k] - in_pos):
                k -= 1
            centre = marks[k]
            period = periods[min(centre, n - 1)]
            half = max(4, int(np.round(period)))
            lo = centre - half
            hi = centre + half
            clip_lo = max(0, lo)
            clip_hi = min(n, hi)
            if clip_hi <= clip_lo:
                out_pos += period
                continue
            w0 = win_offset[half]
            ratio = 1.0
            if have_ratio:
                ratio = np.interp(centre / sr, ratio_t, ratio_v)
                if ratio < 0.25:
                    ratio = 0.25
                elif ratio > 4.0:
                    ratio = 4.0
            dst = int(np.round(out_pos)) + pad - half
            for j in range(2 * half):
                w = win_flat[w0 + j]
                src = lo + j
                if clip_lo <= src < clip_hi:
                    acc[dst + j] += np.float32(y[src] * w)
                norm[dst + j] += w
            out_pos += period / ratio
        return acc, norm


_WIN_TABLE: tuple[np.ndarray, np.ndarray] | None = None


def _window_table(max_half: int) -> tuple[np.ndarray, np.ndarray]:
    """Every grain window np.hanning(2 * half), half = 0..max_half, laid end to end."""
    global _WIN_TABLE
    if _WIN_TABLE is None or _WIN_TABLE[1].size <= max_half:
        top = max(max_half, 2048)
        offsets = np.zeros(top + 1, dtype=np.int64)
        parts, pos = [], 0
        for half in range(top + 1):
            offsets[half] = pos
            w = np.hanning(2 * half).astype(np.float32)
            parts.append(w)
            pos += w.size
        _WIN_TABLE = (np.concatenate(parts).astype(np.float32), offsets)
    return _WIN_TABLE


def find_pitch_marks(
    y: np.ndarray, sr: int, periods: np.ndarray, voiced_mask: np.ndarray | None = None
) -> np.ndarray:
    """Glottal-pulse positions, refined to the local peak of the low-passed signal.

    Marks are placed across unvoiced audio too, at a nominal rate, so that
    time-stretching a breath or a consonant still works.
    """
    n = len(y)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    low = _lowpass(np.abs(y).astype(np.float32), sr, 500.0)
    if _HAVE_NUMBA:
        has_voiced = voiced_mask is not None
        voiced = (np.asarray(voiced_mask, dtype=np.bool_) if has_voiced else np.zeros(0, dtype=np.bool_))
        return _marks_kernel(np.ascontiguousarray(low, dtype=np.float32),
                             np.ascontiguousarray(periods, dtype=np.float64), voiced, has_voiced)
    return _find_pitch_marks_py(low, n, periods, voiced_mask)


def _find_pitch_marks_py(low, n, periods, voiced_mask) -> np.ndarray:
    """Reference implementation of the mark search (also the fallback without numba)."""
    marks: list[int] = []
    pos = float(periods[0])

    while pos < n - 1:
        idx = int(pos)
        period = float(periods[min(idx, n - 1)])
        can_refine = voiced_mask is None or (idx < len(voiced_mask) and voiced_mask[idx])

        if can_refine:
            half = max(2, int(period * 0.35))
            lo = max(0, idx - half)
            hi = min(n, idx + half + 1)
            if hi > lo:
                idx = lo + int(np.argmax(low[lo:hi]))

        if marks and idx <= marks[-1]:
            idx = marks[-1] + max(2, int(period * 0.5))
            if idx >= n:
                break
        marks.append(idx)
        pos = idx + float(periods[min(idx, n - 1)])

    return np.asarray(marks, dtype=np.int64)


def _formant_grain(
    y: np.ndarray, centre: int, half: int, formant_ratio: float
) -> np.ndarray:
    """A grain whose spectral envelope is shifted by ``formant_ratio``.

    The source region is resampled and the window applied afterwards, rather
    than windowing first and resampling the result. Doing it the other way
    round meant that lowering formants produced a longer grain which was then
    *cropped* back to length -- slicing the taper off a windowed grain, which
    splatters broadband noise across the spectrum. That noise was bright enough
    to cancel out the darkening being asked for, and it left the window that
    was actually applied different from the one the normalisation sum expects.
    """
    source_half = max(4, int(round(half * formant_ratio)))
    lo, hi = centre - source_half, centre + source_half
    clip_lo, clip_hi = max(0, lo), min(y.size, hi)
    source = np.zeros(2 * source_half, dtype=np.float32)
    if clip_hi > clip_lo:
        source[clip_lo - lo:clip_hi - lo] = y[clip_lo:clip_hi]
    if source_half == half:
        return source
    # A longer source squeezed into the grain raises the formants; a shorter
    # one stretched out lowers them.
    return resample(source, 2 * half).astype(np.float32)


def synthesize(
    y: np.ndarray,
    sr: int,
    marks: np.ndarray,
    periods: np.ndarray,
    *,
    time_map: TimeMap | None = None,
    pitch_ratio_times: np.ndarray | None = None,
    pitch_ratio: np.ndarray | None = None,
    formant_ratio: float = 1.0,
    formant_ratio_times: np.ndarray | None = None,
    formant_ratios: np.ndarray | None = None,
    output_duration: float | None = None,
) -> np.ndarray:
    """Lay grains from ``y`` onto a new time grid.

    ``pitch_ratio`` is sampled on ``pitch_ratio_times`` (seconds, *input* time)
    and means target_f0 / original_f0. ``time_map`` maps output time to input
    time; leave it out to keep the original timing.

    ``formant_ratio`` shifts the spectral envelope of every grain; passing
    ``formant_ratios`` as well gives a curve on top of it, which is how one
    note can be given a different vowel character from its neighbours.
    """
    n = len(y)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    tmap = (time_map or TimeMap.identity(n / sr)).sanitise()
    out_seconds = output_duration if output_duration is not None else tmap.output_duration
    out_len = max(1, int(round(out_seconds * sr)))
    if marks.size == 0:
        # Shorter than one pitch period: nothing to lay grains from. Returning
        # nothing made a short clip vanish; pass it through as it was sung.
        out = np.zeros(out_len, dtype=np.float32)
        out[:min(n, out_len)] = np.asarray(y[:out_len], dtype=np.float32)
        return out

    have_ratio = pitch_ratio is not None and pitch_ratio_times is not None
    if have_ratio:
        ratio_t = np.asarray(pitch_ratio_times, dtype=float)
        ratio_v = np.asarray(pitch_ratio, dtype=float)
        ratio_v = np.where(np.isfinite(ratio_v) & (ratio_v > 0), ratio_v, 1.0)

    have_formant_curve = formant_ratios is not None and formant_ratio_times is not None
    if have_formant_curve:
        formant_t = np.asarray(formant_ratio_times, dtype=float)
        formant_v = np.asarray(formant_ratios, dtype=float)
        formant_v = np.where(np.isfinite(formant_v) & (formant_v > 0), formant_v, 1.0)

    pad = int(np.max(periods)) * 2 + 8

    # The common case -- no formant shift anywhere -- runs compiled, off the interpreter lock.
    if _HAVE_NUMBA and abs(formant_ratio - 1.0) <= 1e-3 and not have_formant_curve:
        max_half = max(4, int(np.round(float(np.max(periods)))))
        win_flat, win_offset = _window_table(max_half)
        acc, norm = _synth_kernel(
            np.ascontiguousarray(y, dtype=np.float32), float(sr), np.ascontiguousarray(marks, dtype=np.int64),
            np.ascontiguousarray(periods, dtype=np.float64), int(out_len), int(pad),
            np.ascontiguousarray(tmap.output_times, dtype=np.float64),
            np.ascontiguousarray(tmap.input_times, dtype=np.float64),
            bool(have_ratio),
            np.ascontiguousarray(ratio_t if have_ratio else np.zeros(1), dtype=np.float64),
            np.ascontiguousarray(ratio_v if have_ratio else np.ones(1), dtype=np.float64),
            win_flat, win_offset,
        )
        result = acc[pad:pad + out_len]
        scale = norm[pad:pad + out_len]
        np.divide(result, np.maximum(scale, 0.35), out=result)
        return np.clip(result, -4.0, 4.0).astype(np.float32)

    acc = np.zeros(out_len + 2 * pad, dtype=np.float32)
    norm = np.zeros(out_len + 2 * pad, dtype=np.float32)

    out_pos = 0.0
    guard = 0
    max_grains = out_len // 8 + 1024

    while out_pos < out_len and guard < max_grains:
        guard += 1
        in_time = float(tmap.to_input(out_pos / sr))
        if in_time < 0.0:
            # The map is asking for audio from before the recording starts,
            # which is what sliding the *first* note of a clip later by hand
            # asks for: nothing was sung in front of it, so the clip has to
            # open with the silence the move creates. Clamping to sample 0
            # instead laid the same grain down over and over -- at the note's
            # own pitch, and at full level for a clip trimmed into the note --
            # so the note sounded as though it started where it always had and
            # merely ran longer. Which is the move not happening at all.
            out_pos += float(periods[0])
            continue
        in_pos = int(np.clip(in_time * sr, 0, n - 1))

        k = int(np.searchsorted(marks, in_pos))
        if k >= marks.size:
            k = marks.size - 1
        elif k > 0 and abs(marks[k - 1] - in_pos) < abs(marks[k] - in_pos):
            k -= 1
        centre = int(marks[k])

        period = float(periods[min(centre, n - 1)])
        half = max(4, int(round(period)))
        lo, hi = centre - half, centre + half
        clip_lo, clip_hi = max(0, lo), min(n, hi)
        if clip_hi <= clip_lo:
            out_pos += period
            continue

        window = _hann(2 * half)
        shift = formant_ratio
        if have_formant_curve:
            shift *= float(np.interp(centre / sr, formant_t, formant_v))

        if abs(shift - 1.0) > 1e-3:
            grain = _formant_grain(y, centre, half, shift) * window
        else:
            grain = np.zeros(2 * half, dtype=np.float32)
            grain[clip_lo - lo:clip_hi - lo] = y[clip_lo:clip_hi]
            grain = grain * window

        ratio = 1.0
        if have_ratio:
            ratio = float(np.interp(centre / sr, ratio_t, ratio_v))
            ratio = float(np.clip(ratio, 0.25, 4.0))

        dst = int(round(out_pos)) + pad - half
        acc[dst:dst + grain.size] += grain
        norm[dst:dst + window.size] += window

        out_pos += period / ratio

    result = acc[pad:pad + out_len]
    scale = norm[pad:pad + out_len]
    # Window-sum normalisation, floored so quiet gaps are not amplified.
    np.divide(result, np.maximum(scale, 0.35), out=result)
    return np.clip(result, -4.0, 4.0).astype(np.float32)


def process(
    y: np.ndarray,
    sr: int,
    f0_times: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray | None = None,
    *,
    time_map: TimeMap | None = None,
    pitch_ratio_times: np.ndarray | None = None,
    pitch_ratio: np.ndarray | None = None,
    formant_semitones: float = 0.0,
    formant_curve_times: np.ndarray | None = None,
    formant_curve_semitones: np.ndarray | None = None,
    output_duration: float | None = None,
) -> np.ndarray:
    """Convenience wrapper: analysis curves in, processed audio out."""
    mono = np.asarray(y, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1).astype(np.float32)
    if mono.size == 0:
        return mono

    periods = period_curve(mono.size, sr, f0_times, f0_hz, voiced)
    voiced_samples = None
    if voiced is not None:
        t = np.arange(mono.size) / sr
        voiced_samples = (
            np.interp(t, np.asarray(f0_times, float), np.asarray(voiced, float)) > 0.5
        )
    marks = find_pitch_marks(mono, sr, periods, voiced_samples)
    return synthesize(
        mono,
        sr,
        marks,
        periods,
        time_map=time_map,
        pitch_ratio_times=pitch_ratio_times,
        pitch_ratio=pitch_ratio,
        formant_ratio=float(2.0 ** (formant_semitones / 12.0)),
        formant_ratio_times=formant_curve_times,
        formant_ratios=(
            None if formant_curve_semitones is None
            else np.power(2.0, np.asarray(formant_curve_semitones, dtype=float) / 12.0)
        ),
        output_duration=output_duration,
    )
