"""Acapella Studio's own voice effects: ensemble, flanger, saturator, harmonizer, vocoder, and
an algorithmic reverb with Room / Hall / Plate presets.

Each one is a small sample-by-sample algorithm (numba-compiled here) with an exact
C++ twin in the real-time engine (engine/fx/StrataFx.cpp, the "voxfx" section), so a
song sounds the same played live and rendered: both carry their state from sample
to sample, so processing in blocks of any size gives the same output as one pass.
engine/fx/voxfx_parity.py compares the two.

Shared conventions (keep them identical in C++):

* Delay rings have a fixed size M and a write index w. A read ``d`` samples back
  (d >= 1, fractional allowed) is ``buf[(w - d) mod M]`` with linear interpolation
  between floor and floor + 1; the current sample is written *after* reading.
* Parameters are constant over a block; ``process_automated`` changes them every
  AUTOMATION_BLOCK samples (the C++ chain changes them per audio block).
* All maths in double precision; the output is float32.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*_a, **_k):
        def wrap(fn):
            return fn
        return wrap

AUTOMATION_BLOCK = 1024
TWO_PI = 2.0 * math.pi

SATURATOR_CHARACTERS = ("tape", "tube", "fuzz")
REVERB_PRESETS = ("Room", "Hall", "Plate")
#: Per preset: the eight feedback-line lengths (ms, before Size), the four input
#: diffusers (ms), the diffusers' gain -- and the knob values the preset sets.
REVERB_TABLES = {
    "Room": ((7.1, 8.3, 9.7, 11.3, 12.7, 14.1, 15.9, 17.3), (1.3, 2.1, 3.4, 4.7), 0.65,
             {"size": 0.35, "decay_s": 0.7, "predelay_ms": 4.0, "damping": 0.55, "width": 0.8, "mix": 0.18}),
    "Hall": ((29.7, 33.1, 37.9, 41.3, 47.1, 51.7, 57.3, 63.1), (3.1, 4.7, 7.3, 11.3), 0.70,
             {"size": 0.7, "decay_s": 2.8, "predelay_ms": 22.0, "damping": 0.45, "width": 1.0, "mix": 0.22}),
    "Plate": ((13.7, 16.1, 19.3, 21.7, 24.1, 27.9, 30.7, 33.3), (0.9, 1.7, 2.9, 4.3), 0.78,
              {"size": 0.5, "decay_s": 1.8, "predelay_ms": 8.0, "damping": 0.2, "width": 1.0, "mix": 0.2}),
}
#: Each FDN line's injection sign and stereo pick-up (the same in C++).
REVERB_INJECT = (1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
MAX_VOCODER_BANDS = 32


def _db(x: float) -> float:
    return 10.0 ** (float(x) / 20.0)


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------
@njit(cache=True, fastmath=False, nogil=True)
def _read(buf, m, w, d):  # pragma: no cover - compiled
    rp = w - d
    i = math.floor(rp)
    f = rp - i
    a = int(i) % m
    b = (a + 1) % m
    return buf[a] * (1.0 - f) + buf[b] * f


@njit(cache=True, fastmath=False, nogil=True)
def _ensemble(x, out, sr, rate, depth_ms, delay_ms, spread, mix, ring, w, phase):  # pragma: no cover
    n, ch = x.shape
    m = ring.shape[1]
    for i in range(n):
        for c in range(ch):
            acc = 0.0
            side = -1.0 if c % 2 == 0 else 1.0
            for v in range(3):
                d = (delay_ms + depth_ms * 0.5 * (1.0 + math.sin(TWO_PI * (phase[0] + v / 3.0)))) * sr / 1000.0
                y = _read(ring[c], m, w[0], d)
                if ch == 1:
                    wt = 1.0 / 3.0
                else:
                    p = (v - 1.0) * spread
                    wt = (1.0 + side * p) * 0.5 * (2.0 / 3.0)
                acc += wt * y
            xv = x[i, c]
            ring[c, w[0]] = xv
            out[i, c] = (1.0 - mix) * xv + mix * acc
        w[0] = (w[0] + 1) % m
        phase[0] += rate / sr
        phase[0] -= math.floor(phase[0])


@njit(cache=True, fastmath=False, nogil=True)
def _flanger(x, out, sr, rate, depth, delay_ms, feedback, mix, ring, w, phase):  # pragma: no cover
    n, ch = x.shape
    m = ring.shape[1]
    for i in range(n):
        for c in range(ch):
            d = (0.1 + delay_ms * (1.0 + depth * math.sin(TWO_PI * (phase[0] + 0.25 * c)))) * sr / 1000.0
            y = _read(ring[c], m, w[0], d)
            xv = x[i, c]
            ring[c, w[0]] = xv + feedback * y
            out[i, c] = (1.0 - mix) * xv + mix * y
        w[0] = (w[0] + 1) % m
        phase[0] += rate / sr
        phase[0] -= math.floor(phase[0])


@njit(cache=True, fastmath=False, nogil=True)
def _saturator(x, out, sr, drive_db, character, tone, out_db, mix, state):  # pragma: no cover
    n, ch = x.shape
    g = 10.0 ** (drive_db / 20.0)
    comp = 10.0 ** (-drive_db / 40.0) * 10.0 ** (out_db / 20.0)
    r = 1.0 - TWO_PI * 10.0 / sr
    a = math.exp(-TWO_PI * 1000.0 / sr)
    lo_g = 10.0 ** (-tone * 6.0 / 20.0)
    hi_g = 10.0 ** (tone * 6.0 / 20.0)
    bias = math.tanh(0.25)
    for i in range(n):
        for c in range(ch):
            xv = x[i, c]
            u = g * xv
            if character == 0:
                s = math.tanh(u)
            elif character == 1:
                s0 = math.tanh(u + 0.25) - bias
                s = s0 - state[c, 0] + r * state[c, 1]
                state[c, 0] = s0
                state[c, 1] = s
            else:
                cl = 1.0 if u > 1.0 else (-1.0 if u < -1.0 else u)
                s = 0.85 * cl + 0.15 * math.tanh(u)
            state[c, 2] = (1.0 - a) * s + a * state[c, 2]
            hi = s - state[c, 2]
            s = state[c, 2] * lo_g + hi * hi_g
            out[i, c] = (1.0 - mix) * xv + mix * s * comp


@njit(cache=True, fastmath=False, nogil=True)
def _harmonizer(x, out, sr, ratios, gains, dry, window_ms, ring, w, phases):  # pragma: no cover
    n, ch = x.shape
    m = ring.shape[1]
    win = window_ms * sr / 1000.0
    nv = ratios.shape[0]
    for i in range(n):
        for c in range(ch):
            xv = x[i, c]
            acc = dry * xv
            for v in range(nv):
                p1 = phases[v]
                p2 = p1 + 0.5
                p2 -= math.floor(p2)
                y1 = _read(ring[c], m, w[0], 1.0 + p1 * win)
                y2 = _read(ring[c], m, w[0], 1.0 + p2 * win)
                g1 = 0.5 - 0.5 * math.cos(TWO_PI * p1)
                g2 = 0.5 - 0.5 * math.cos(TWO_PI * p2)
                acc += gains[v] * (g1 * y1 + g2 * y2)
            ring[c, w[0]] = xv
            out[i, c] = acc
        w[0] = (w[0] + 1) % m
        for v in range(nv):
            phases[v] += (1.0 - ratios[v]) / win
            phases[v] -= math.floor(phases[v])


@njit(cache=True, fastmath=False, nogil=True)
def _biquad(z, k, b0, b2, a1, a2, xin):  # pragma: no cover - compiled; bandpass: b1 = 0
    y = b0 * xin + z[k, 0]
    z[k, 0] = -a1 * y + z[k, 1]
    z[k, 1] = b2 * xin - a2 * y
    return y


@njit(cache=True, fastmath=False, nogil=True)
def _vocoder(x, key, has_key, out, sr, nb, coef, a_att, a_rel, noise_amt, carrier_hz, gain,
             zmod, zcar, env, saw, seed):  # pragma: no cover
    n, ch = x.shape
    kch = key.shape[1]
    for i in range(n):
        if has_key:
            k = 0.0
            for j in range(kch):
                k += key[i, j]
            k /= kch
        else:
            saw[0] += carrier_hz / sr
            saw[0] -= math.floor(saw[0])
            k = (2.0 * saw[0] - 1.0) * 0.5
        seed[0] = (seed[0] * 1664525 + 1013904223) % 4294967296
        k += noise_amt * 0.5 * (seed[0] / 4294967296.0 * 2.0 - 1.0)
        for c in range(ch):
            out[i, c] = 0.0
        for b in range(nb):
            b0, b2, a1, a2 = coef[b, 0], coef[b, 1], coef[b, 2], coef[b, 3]
            cv = _biquad(zcar, 2 * b + 1, b0, b2, a1, a2, _biquad(zcar, 2 * b, b0, b2, a1, a2, k))
            for c in range(ch):
                mv = _biquad(zmod[c], 2 * b + 1, b0, b2, a1, a2, _biquad(zmod[c], 2 * b, b0, b2, a1, a2, x[i, c]))
                e = abs(mv)
                a = a_att if e > env[c, b] else a_rel
                env[c, b] = a * env[c, b] + (1.0 - a) * e
                out[i, c] += cv * env[c, b] * gain


@njit(cache=True, fastmath=False, nogil=True)
def _reverb(x, out, sr, lens, gains, damp, dlens, dg, pre, width, mix,
            lines, lw, diff, dw, prering, pw, lp):  # pragma: no cover
    n, ch = x.shape
    lm = lines.shape[1]
    dm = diff.shape[1]
    pm = prering.shape[0]
    o = np.empty(8)
    s = np.empty(8)
    for i in range(n):
        u = 0.0
        for c in range(ch):
            u += x[i, c]
        u /= ch
        # Pre-delay.
        if pre >= 1:
            v = prering[(pw[0] - pre) % pm]
        else:
            v = u
        prering[pw[0]] = u
        pw[0] = (pw[0] + 1) % pm
        u = v
        # Input diffusion: four Schroeder allpasses.
        for j in range(4):
            dv = diff[j, (dw[0] - dlens[j]) % dm]
            y = -dg * u + dv
            diff[j, dw[0]] = u + dg * y
            u = y
        dw[0] = (dw[0] + 1) % dm
        # The feedback delay network: eight lines, damped, Householder-mixed.
        total = 0.0
        for k in range(8):
            o[k] = lines[k, (lw[0] - lens[k]) % lm]
            lp[k] = (1.0 - damp) * o[k] + damp * lp[k]
            s[k] = lp[k] * gains[k]
            total += s[k]
        for k in range(8):
            inj = 1.0 if (k == 0 or k == 1 or k == 4 or k == 6) else -1.0
            lines[k, lw[0]] = s[k] - 0.25 * total + 0.35 * inj * u
        lw[0] = (lw[0] + 1) % lm
        left = 0.3 * (o[0] + o[2] - o[4] + o[6])
        right = 0.3 * (o[1] + o[3] - o[5] + o[7])
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right) * width
        left, right = mid + side, mid - side
        for c in range(ch):
            if ch == 1:
                wet = 0.5 * (left + right)
            else:
                wet = left if c % 2 == 0 else right
            out[i, c] = (1.0 - mix) * x[i, c] + mix * wet


# --------------------------------------------------------------------------
# Processors
# --------------------------------------------------------------------------
class KernelProcessor:
    """A sample-by-sample effect: state kept across blocks, parameters per block."""

    accepts_sidechain = False

    def __init__(self, params: dict) -> None:
        self.params = dict(params)
        self._ready = None            # (sr, channels) the state was made for

    # -- for subclasses ----------------------------------------------------
    def setup(self, sr: float, channels: int) -> None:
        raise NotImplementedError

    def run(self, x: np.ndarray, out: np.ndarray, sr: float, key: np.ndarray | None) -> None:
        raise NotImplementedError

    # -- the Processor protocol ---------------------------------------------
    def reset(self) -> None:
        self._ready = None

    @staticmethod
    def _frames(audio: np.ndarray) -> tuple[np.ndarray, bool, bool]:
        a = np.asarray(audio)
        mono = a.ndim == 1
        if mono:
            a = a[:, None]
        transposed = a.shape[0] < a.shape[1] and a.shape[1] > 8
        if transposed:
            a = a.T
        return np.ascontiguousarray(a, dtype=np.float64), mono, transposed

    @staticmethod
    def _back(out: np.ndarray, mono: bool, transposed: bool) -> np.ndarray:
        out = out.astype(np.float32)
        if mono:
            return out[:, 0]
        return out.T if transposed else out

    def _key(self, sidechain, n: int) -> np.ndarray | None:
        if sidechain is None:
            return None
        k = np.asarray(sidechain, dtype=np.float64)
        if k.ndim == 1:
            k = k[:, None]
        if k.shape[0] < n:
            k = np.pad(k, ((0, n - k.shape[0]), (0, 0)))
        return np.ascontiguousarray(k[:n])

    def process(self, audio: np.ndarray, sample_rate: float, sidechain=None) -> np.ndarray:
        x, mono, transposed = self._frames(audio)
        if x.size == 0:
            return audio
        self.setup(float(sample_rate), x.shape[1])
        out = np.empty_like(x)
        self.run(x, out, float(sample_rate), self._key(sidechain, x.shape[0]))
        return self._back(out, mono, transposed)

    def process_automated(self, audio: np.ndarray, sample_rate: float, curves: dict,
                          start_seconds: float = 0.0) -> np.ndarray:
        """Parameters that move (track automation): set at the start of every block."""
        x, mono, transposed = self._frames(audio)
        if x.size == 0:
            return audio
        sr = float(sample_rate)
        saved = dict(self.params)
        self.setup(sr, x.shape[1])
        out = np.empty_like(x)
        try:
            for start in range(0, x.shape[0], AUTOMATION_BLOCK):
                t = start_seconds + start / sr
                for key, (times, values) in curves.items():
                    if key in self.params and not isinstance(self.params[key], str):
                        self.params[key] = float(np.interp(t, times, values))
                stop = min(x.shape[0], start + AUTOMATION_BLOCK)
                block_out = np.empty((stop - start, x.shape[1]))
                self.run(np.ascontiguousarray(x[start:stop]), block_out, sr, None)
                out[start:stop] = block_out
        finally:
            self.params = saved
        return self._back(out, mono, transposed)


class Ensemble(KernelProcessor):
    def setup(self, sr, channels):
        self.ring = np.zeros((channels, int(sr * 0.06) + 8))
        self.w = np.zeros(1, np.int64)
        self.phase = np.zeros(1)

    def run(self, x, out, sr, key):
        p = self.params
        _ensemble(x, out, sr, float(p["rate_hz"]), float(p["depth_ms"]), float(p["delay_ms"]),
                  float(p["spread"]), float(p["mix"]), self.ring, self.w, self.phase)


class Flanger(KernelProcessor):
    def setup(self, sr, channels):
        self.ring = np.zeros((channels, int(sr * 0.025) + 8))
        self.w = np.zeros(1, np.int64)
        self.phase = np.zeros(1)

    def run(self, x, out, sr, key):
        p = self.params
        _flanger(x, out, sr, float(p["rate_hz"]), float(p["depth"]), float(p["delay_ms"]),
                 float(p["feedback"]), float(p["mix"]), self.ring, self.w, self.phase)


class Saturator(KernelProcessor):
    def setup(self, sr, channels):
        self.state = np.zeros((channels, 3))

    def run(self, x, out, sr, key):
        p = self.params
        character = SATURATOR_CHARACTERS.index(p["character"]) if p["character"] in SATURATOR_CHARACTERS else 0
        _saturator(x, out, sr, float(p["drive_db"]), character, float(p["tone"]),
                   float(p["output_db"]), float(p["mix"]), self.state)


class Harmonizer(KernelProcessor):
    def setup(self, sr, channels):
        self.ring = np.zeros((channels, int(sr * 0.13) + 8))
        self.w = np.zeros(1, np.int64)
        self.phases = np.zeros(2)

    def run(self, x, out, sr, key):
        p = self.params
        ratios = np.array([2.0 ** (float(p["voice1_st"]) / 12.0), 2.0 ** (float(p["voice2_st"]) / 12.0)])
        gains = np.array([0.0 if p["voice1_db"] <= -48 else _db(p["voice1_db"]),
                          0.0 if p["voice2_db"] <= -48 else _db(p["voice2_db"])])
        dry = 0.0 if p["dry_db"] <= -48 else _db(p["dry_db"])
        _harmonizer(x, out, sr, ratios, gains, dry, float(p["window_ms"]), self.ring, self.w, self.phases)


def vocoder_coefficients(sr: float, bands: int, low: float, high: float) -> np.ndarray:
    """(b0, b2, a1, a2) per band: RBJ constant-peak band-pass, normalised by a0."""
    bands = max(1, min(MAX_VOCODER_BANDS, int(round(bands))))
    high = max(high, low * 1.5)
    octaves = math.log2(high / low)
    bpo = bands / octaves
    step = 2.0 ** (1.0 / bpo)
    q = math.sqrt(step) / (step - 1.0)
    coef = np.zeros((MAX_VOCODER_BANDS, 4))
    for b in range(bands):
        f = low * (high / low) ** ((b + 0.5) / bands)
        f = min(f, 0.45 * sr)
        w0 = TWO_PI * f / sr
        alpha = math.sin(w0) / (2.0 * q)
        a0 = 1.0 + alpha
        coef[b] = (alpha / a0, -alpha / a0, -2.0 * math.cos(w0) / a0, (1.0 - alpha) / a0)
    return coef


class Vocoder(KernelProcessor):
    accepts_sidechain = True

    def setup(self, sr, channels):
        self.zmod = np.zeros((channels, 2 * MAX_VOCODER_BANDS, 2))
        self.zcar = np.zeros((2 * MAX_VOCODER_BANDS, 2))
        self.env = np.zeros((channels, MAX_VOCODER_BANDS))
        self.saw = np.zeros(1)
        self.seed = np.array([22222], dtype=np.int64)

    def run(self, x, out, sr, key):
        p = self.params
        nb = max(1, min(MAX_VOCODER_BANDS, math.floor(float(p["bands"]) + 0.5)))
        coef = vocoder_coefficients(sr, nb, float(p["low_hz"]), float(p["high_hz"]))
        a_att = math.exp(-1.0 / max(1e-6, sr * float(p["attack_ms"]) / 1000.0))
        a_rel = math.exp(-1.0 / max(1e-6, sr * float(p["release_ms"]) / 1000.0))
        gain = _db(p["output_db"]) * 8.0
        k = key if key is not None else np.zeros((x.shape[0], 1))
        _vocoder(x, k, key is not None, out, sr, nb, coef, a_att, a_rel, float(p["noise"]),
                 float(p["carrier_hz"]), gain, self.zmod, self.zcar, self.env, self.saw, self.seed)


class Reverb(KernelProcessor):
    def setup(self, sr, channels):
        self.lines = np.zeros((8, int(sr * 0.0631 * 1.5) + 16))
        self.lw = np.zeros(1, np.int64)
        self.diff = np.zeros((4, int(sr * 0.0115) + 8))
        self.dw = np.zeros(1, np.int64)
        self.pre = np.zeros(int(sr * 0.2) + 8)
        self.pw = np.zeros(1, np.int64)
        self.lp = np.zeros(8)

    def tables(self, sr):
        p = self.params
        preset = p["preset"] if p["preset"] in REVERB_TABLES else "Hall"
        lines_ms, diff_ms, dg, _knobs = REVERB_TABLES[preset]
        scale = 0.5 + float(p["size"])
        lens = np.array([max(2, math.floor(ms * scale * sr / 1000.0 + 0.5)) for ms in lines_ms], np.int64)
        dlens = np.array([max(1, math.floor(ms * sr / 1000.0 + 0.5)) for ms in diff_ms], np.int64)
        decay = max(0.05, float(p["decay_s"]))
        gains = np.array([10.0 ** (-3.0 * n / (decay * sr)) for n in lens])
        return lens, gains, dlens, dg

    def run(self, x, out, sr, key):
        p = self.params
        lens, gains, dlens, dg = self.tables(sr)
        pre = math.floor(float(p["predelay_ms"]) * sr / 1000.0 + 0.5)
        _reverb(x, out, sr, lens, gains, float(p["damping"]) * 0.85, dlens, dg, pre,
                float(p["width"]), float(p["mix"]), self.lines, self.lw, self.diff, self.dw,
                self.pre, self.pw, self.lp)
