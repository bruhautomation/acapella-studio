"""A parametric EQ, written out rather than wrapped.

Six bands, each of which can be a bell, a shelf or a filter. The point of this
one is that it is *visual*: you see the response and drag it. That is the whole
reason the biquads are here instead of pedalboard's -- a drawn curve has to come
from the same coefficients as the audio, or the display is a guess at somebody
else's filter design and the EQ lies to you about what it is doing. Here
:func:`response_db` and :class:`ParametricEq` read the same maths.

Kept free of any dependency on :mod:`acapella.fx.builtins` so that the registry
can import *this* (and the editor can import it for drawing) without a cycle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import sosfilt

#: How many bands an EQ has. Fixed rather than growable: the settings live in a
#: flat ``{name: value}`` dict that presets, undo and the project file all
#: understand, and six is enough to shape a voice without becoming a spectrum
#: editor.
BANDS = 6

OFF = "off"
PEAK = "peak"
LOW_SHELF = "low shelf"
HIGH_SHELF = "high shelf"
HIGH_PASS = "high-pass"
LOW_PASS = "low-pass"

BAND_TYPES = (OFF, PEAK, LOW_SHELF, HIGH_SHELF, HIGH_PASS, LOW_PASS)

#: Which types are shaped by their gain. A pass filter ignores it, which the
#: editor uses to decide whether dragging a handle up and down means anything.
GAIN_TYPES = (PEAK, LOW_SHELF, HIGH_SHELF)

#: Bands start spread across the range so that there is always a handle near
#: whatever you want to grab, all at 0 dB so inserting one changes nothing.
DEFAULT_FREQS = (80.0, 240.0, 700.0, 2000.0, 5000.0, 12000.0)

FREQ_MIN, FREQ_MAX = 20.0, 20000.0
GAIN_MIN, GAIN_MAX = -24.0, 24.0
Q_MIN, Q_MAX = 0.1, 12.0


def key_for(index: int, field: str) -> str:
    """The flat parameter name for one band's setting, e.g. ``b3_freq``."""
    return f"b{index + 1}_{field}"


def param_table() -> list[tuple]:
    """Every parameter, as (key, label, lo, hi, default, unit, step, log, choices).

    Plain tuples rather than ``ParamSpec`` objects so this module stays
    independent of the effect registry; :mod:`acapella.fx.builtins` turns them
    into specs when it registers the effect.
    """
    rows: list[tuple] = []
    for i, freq in enumerate(DEFAULT_FREQS):
        n = i + 1
        rows.append((key_for(i, "type"), f"{n} type", 0.0, 0.0, PEAK, "", 1.0, False,
                     BAND_TYPES))
        rows.append((key_for(i, "freq"), f"{n} freq", FREQ_MIN, FREQ_MAX, freq, "Hz",
                     1.0, True, ()))
        rows.append((key_for(i, "gain"), f"{n} gain", GAIN_MIN, GAIN_MAX, 0.0, "dB",
                     0.1, False, ()))
        rows.append((key_for(i, "q"), f"{n} Q", Q_MIN, Q_MAX, 1.0, "", 0.05, False, ()))
    return rows


def defaults() -> dict:
    return {row[0]: row[4] for row in param_table()}


@dataclass(frozen=True)
class Band:
    kind: str
    freq: float
    gain_db: float
    q: float

    def is_flat(self) -> bool:
        """Does this band do nothing at all?"""
        if self.kind == OFF:
            return True
        return self.kind in GAIN_TYPES and abs(self.gain_db) < 1e-6


def bands_from(params: dict) -> list[Band]:
    """Read the flat parameter dict back into bands, missing values defaulted."""
    fallback = defaults()
    out: list[Band] = []
    for i in range(BANDS):
        def value(field: str):
            key = key_for(i, field)
            return params.get(key, fallback[key])

        kind = value("type")
        out.append(Band(
            kind=kind if kind in BAND_TYPES else PEAK,
            freq=float(value("freq")),
            gain_db=float(value("gain")),
            q=float(value("q")),
        ))
    return out


def _biquad(band: Band, sample_rate: float):
    """RBJ cookbook coefficients as (b0, b1, b2, a1, a2), normalised by a0.

    ``None`` when the band does nothing, so a flat EQ costs no filtering at all
    and the drawn curve is exactly zero rather than a sum of rounding errors.
    """
    if band.is_flat():
        return None

    nyquist = sample_rate * 0.5
    freq = float(np.clip(band.freq, 1.0, nyquist * 0.999))
    q = float(np.clip(band.q, 0.05, 40.0))
    w0 = 2.0 * np.pi * freq / sample_rate
    cos_w0 = float(np.cos(w0))
    sin_w0 = float(np.sin(w0))
    alpha = sin_w0 / (2.0 * q)

    if band.kind == PEAK:
        amp = 10.0 ** (band.gain_db / 40.0)
        b0, b1, b2 = 1.0 + alpha * amp, -2.0 * cos_w0, 1.0 - alpha * amp
        a0, a1, a2 = 1.0 + alpha / amp, -2.0 * cos_w0, 1.0 - alpha / amp
    elif band.kind in (LOW_SHELF, HIGH_SHELF):
        amp = 10.0 ** (band.gain_db / 40.0)
        root = 2.0 * np.sqrt(amp) * alpha
        plus, minus = amp + 1.0, amp - 1.0
        if band.kind == LOW_SHELF:
            b0 = amp * (plus - minus * cos_w0 + root)
            b1 = 2.0 * amp * (minus - plus * cos_w0)
            b2 = amp * (plus - minus * cos_w0 - root)
            a0 = plus + minus * cos_w0 + root
            a1 = -2.0 * (minus + plus * cos_w0)
            a2 = plus + minus * cos_w0 - root
        else:
            b0 = amp * (plus + minus * cos_w0 + root)
            b1 = -2.0 * amp * (minus + plus * cos_w0)
            b2 = amp * (plus + minus * cos_w0 - root)
            a0 = plus - minus * cos_w0 + root
            a1 = 2.0 * (minus - plus * cos_w0)
            a2 = plus - minus * cos_w0 - root
    elif band.kind == HIGH_PASS:
        b0 = (1.0 + cos_w0) / 2.0
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) / 2.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif band.kind == LOW_PASS:
        b0 = (1.0 - cos_w0) / 2.0
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) / 2.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    else:                                    # unknown type: leave the audio be
        return None

    if abs(a0) < 1e-12:
        return None
    return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def sos_for(params: dict, sample_rate: float) -> np.ndarray:
    """Second-order sections for the whole EQ; empty when it is flat.

    float32 because ``sosfilt`` promotes its *output* to the coefficients'
    dtype: float64 sections handed back 92 MB of float64 for a 60 s mono part at
    192 kHz where 46 MB of float32 would do, at 96 ms against 71 ms. The
    coefficients are computed in float64 above and only stored narrow, so the
    rounding sits about 100 dB under the signal (largest sample difference
    1.4e-4 on a +/-1 test signal). :func:`response_db` reads :func:`_biquad`
    directly and keeps full precision, so the drawn curve is unchanged.
    """
    rows = []
    for band in bands_from(params):
        coeffs = _biquad(band, sample_rate)
        if coeffs is None:
            continue
        b0, b1, b2, a1, a2 = coeffs
        rows.append([b0, b1, b2, 1.0, a1, a2])
    if not rows:
        return np.zeros((0, 6), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def response_db(params: dict, freqs, sample_rate: float) -> np.ndarray:
    """The EQ's magnitude response at ``freqs``, in dB.

    Bands in series multiply, so in dB they add. Computed from the same
    coefficients the audio goes through, which is the point of the whole module.
    """
    frequencies = np.asarray(freqs, dtype=float)
    total = np.zeros(frequencies.shape, dtype=float)
    z = np.exp(-1j * 2.0 * np.pi * frequencies / sample_rate)

    for band in bands_from(params):
        coeffs = _biquad(band, sample_rate)
        if coeffs is None:
            continue
        b0, b1, b2, a1, a2 = coeffs
        numerator = b0 + b1 * z + b2 * z * z
        denominator = 1.0 + a1 * z + a2 * z * z
        magnitude = np.abs(numerator) / np.maximum(np.abs(denominator), 1e-12)
        total += 20.0 * np.log10(np.maximum(magnitude, 1e-9))
    return total


class ParametricEq:
    """The :class:`~acapella.fx.builtins.Processor` side of the EQ.

    Stateless per call, like every other effect here: the renderer processes
    windows and whole songs through the same chain, and a filter carrying state
    between them would make a windowed render differ from a full one.
    """

    def __init__(self, params: dict) -> None:
        self.params = dict(params)

    def process(self, audio: np.ndarray, sample_rate: float) -> np.ndarray:
        sections = sos_for(self.params, sample_rate)
        if sections.shape[0] == 0:
            return audio
        source = np.asarray(audio, dtype=np.float32)
        filtered = sosfilt(sections, source, axis=0)
        return np.asarray(filtered, dtype=np.float32)
