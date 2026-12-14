"""The built-in effect palette.

Most entries wrap a `pedalboard` (JUCE) processor. A few -- the de-esser and
the multiband compressor -- are written here because vocal work needs them and
pedalboard has no sidechain or crossover primitives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
import pedalboard as pb
from scipy.signal import butter, sosfilt

from . import eq


class Processor(Protocol):
    def process(self, audio: np.ndarray, sample_rate: float) -> np.ndarray: ...


#: The slot parameter that opts a sidechain-capable effect into its sidechain: the owner id of the
#: track/bus that keys it, or "" for none. Who feeds what is decided by the renderer; the effect
#: only sees whether a sidechain array was passed to ``process``.
SIDECHAIN_PARAM = "sidechain"


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    minimum: float
    maximum: float
    default: float
    unit: str = ""
    step: float = 0.1
    log: bool = False
    choices: tuple[str, ...] = ()

    def clamp(self, value: Any) -> Any:
        if self.choices:
            return value if value in self.choices else self.default
        if isinstance(self.default, str):
            # A text parameter -- a file path, in practice -- has no range to
            # clip it to. Sending one through float() raised ValueError and fell
            # back to the default "", so the convolution reverb's chosen impulse
            # response was thrown away on the way to `pb.Convolution("")`: the
            # slot bypassed itself, the rack redrew "no file chosen", and the
            # path was on the model and in the saved project the whole time.
            return self.default if value is None else str(value)
        try:
            return float(np.clip(float(value), self.minimum, self.maximum))
        except (TypeError, ValueError):
            return self.default


@dataclass(frozen=True)
class EffectSpec:
    key: str
    label: str
    category: str
    params: tuple[ParamSpec, ...]
    factory: Callable[[dict[str, Any]], Processor]
    description: str = ""
    #: Parameters that are stored, sanitised and handed to the factory like ``params`` but are not
    #: knobs -- the sidechain source, a string. Kept apart so the rack, which draws a slider for
    #: every entry of ``params``, does not try to draw one for a text value.
    routing: tuple[ParamSpec, ...] = ()

    @property
    def all_params(self) -> tuple[ParamSpec, ...]:
        return self.params + self.routing

    @property
    def accepts_sidechain(self) -> bool:
        return any(p.key == SIDECHAIN_PARAM for p in self.routing)

    def defaults(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.all_params}

    def sanitise(self, params: dict[str, Any]) -> dict[str, Any]:
        merged = self.defaults()
        for p in self.all_params:
            if p.key in params:
                merged[p.key] = p.clamp(params[p.key])
        return merged


# --------------------------------------------------------------------------
# Wrapping pedalboard
# --------------------------------------------------------------------------
#: Frames per call when a long buffer is processed in pieces (about 0.37 s at 44.1 kHz).
CHUNK_FRAMES = 16384
#: Per (plugin class, sample rate, channels): does processing in pieces give exactly the same output?
#: Only for pedalboard's own effects -- see PedalboardProcessor._verdicts.
_CHUNK_SAFE: dict[tuple, bool] = {}
#: Hosted plug-ins: every one has the same Python class, so the class says nothing about them.
_HOSTED_CLASSES = ("VST3Plugin", "AudioUnitPlugin", "ExternalPlugin")
#: The longest block latency looked for, in frames (about 0.17 s at 48 kHz).
MAX_BLOCK_LATENCY = 8192


class PedalboardProcessor:
    """Adapts a pedalboard plugin to the :class:`Processor` protocol.

    pedalboard releases the interpreter lock while a plugin runs, but converting a song-length buffer in
    and out holds it -- tens of milliseconds for a stereo four-minute bus or master, during which the
    audio callback cannot run (heard as crackles and stutters while a render was going). Long buffers
    therefore go through in pieces, carrying the plugin's state from piece to piece, so every hold is
    short. A plugin with internal latency (pitch shifting) would come out shifted that way, so whether a
    plugin type can be pieced is *measured* the first time it is met, and only then used.
    """

    #: Automated parameters change every this many frames (~21 ms at 48 kHz).
    AUTOMATION_BLOCK = 1024

    def __init__(self, plugin: pb.Plugin) -> None:
        self.plugin = plugin
        self.param_map: dict[str, str] = {}
        #: Some plug-ins (DPF ones: Dragonfly Reverb) only reset on the thread that loaded
        #: them and raise anywhere else -- which bypassed them silently. Learned on the first
        #: refusal; from then on this one runs on the plug-in thread.
        self._needs_plugin_thread = False
        #: Stereo-only plug-ins (Dragonfly) refuse a mono track: it goes in as two equal
        #: channels and comes back as their average. Learned on the first refusal.
        self._needs_stereo = False
        #: Measured verdicts (chunk safety, block latency) for a hosted plug-in. Kept on
        #: this instance, which build_slot makes anew for each setting: keyed by class,
        #: the first VST3 measured decided for every other one.
        self._own_verdicts: dict[tuple, object] = {}

    def _verdicts(self) -> dict:
        cls = type(self.plugin)
        if cls.__name__ in _HOSTED_CLASSES or not cls.__module__.startswith("pedalboard"):
            return self._own_verdicts
        return _CHUNK_SAFE

    def _mono_safe(self, call, audio: np.ndarray) -> np.ndarray:
        mono = audio.ndim == 1 or audio.shape[1] == 1
        if mono and self._needs_stereo:
            return self._from_stereo(call(self._to_stereo(audio)), audio)
        try:
            return call(audio)
        except ValueError as exc:
            if not mono or "1-channel" not in str(exc):
                raise
            self._needs_stereo = True
            return self._from_stereo(call(self._to_stereo(audio)), audio)

    @staticmethod
    def _to_stereo(audio: np.ndarray) -> np.ndarray:
        column = audio if audio.ndim == 2 else audio[:, None]
        return np.ascontiguousarray(np.repeat(column, 2, axis=1))

    @staticmethod
    def _from_stereo(out: np.ndarray, like: np.ndarray) -> np.ndarray:
        out = np.asarray(out)
        if out.ndim == 2 and out.shape[1] == 2:
            out = out.mean(axis=1, keepdims=True)
        return out if like.ndim == 2 else out.reshape(-1)

    def _run(self, fn):
        if self._needs_plugin_thread:
            from .plugins import on_plugin_thread

            return on_plugin_thread(fn)
        try:
            return fn()
        except RuntimeError as exc:
            if "main thread" not in str(exc):
                raise
            from .plugins import on_plugin_thread

            self._needs_plugin_thread = True
            return on_plugin_thread(fn)

    def process_automated(self, audio: np.ndarray, sample_rate: float, curves: dict,
                          start_seconds: float = 0.0) -> np.ndarray:
        """``process`` with parameters that move: ``curves`` {param key: (times s, values)}
        (song time); in blocks, each starting with the parameters at its start, the
        plugin's state carried from block to block."""
        n = audio.shape[0]
        block = self.AUTOMATION_BLOCK
        # "#<index>": a hosted plug-in's parameter by number, normalised 0..1.
        raw = {}
        for key in curves:
            if key.startswith("#"):
                try:
                    raw[key] = self.plugin._parameters[int(key[1:])]
                except Exception:  # noqa: BLE001 - no such parameter
                    raw[key] = None
        # Put every moved parameter back afterwards: the instance is reused by the
        # next render, which may have no automation (or a lane since deleted).
        saved = {}
        for key in curves:
            try:
                saved[key] = (raw[key].raw_value if key in raw and raw[key] is not None
                              else None if key in raw else getattr(self.plugin, self.param_map.get(key, key)))
            except Exception:  # noqa: BLE001
                saved[key] = None
        try:
            return self._mono_safe(lambda a: self._run(lambda: self._run_automated(
                a, sample_rate, curves, start_seconds, raw, block, n)), audio)
        finally:
            for key, value in saved.items():
                if value is None:
                    continue
                try:
                    if key in raw:
                        raw[key].raw_value = value
                    else:
                        setattr(self.plugin, self.param_map.get(key, key), value)
                except Exception:  # noqa: BLE001
                    pass

    def _run_automated(self, audio, sample_rate, curves, start_seconds, raw, block, n):
        # Blocks with reset=False get no latency compensation from pedalboard, so a
        # look-ahead limiter came out late. Feed that many frames of silence after
        # the audio and drop as many from the front.
        n = audio.shape[0]
        latency = self._block_latency(sample_rate, audio, block)
        if latency:
            audio = np.concatenate([audio, np.zeros((latency,) + audio.shape[1:], dtype=audio.dtype)])
        total = audio.shape[0]
        out = None
        for i, start in enumerate(range(0, total, block)):
            t = start_seconds + start / float(sample_rate)
            for key, (times, values) in curves.items():
                value = float(np.interp(t, times, values))
                try:
                    if key in raw:
                        if raw[key] is not None:
                            raw[key].raw_value = min(1.0, max(0.0, value))
                    else:
                        setattr(self.plugin, self.param_map.get(key, key), value)
                except Exception:  # noqa: BLE001 - a parameter the plugin refuses
                    pass
            piece = self.plugin.process(audio[start:start + block], sample_rate, reset=(i == 0))
            if out is None:
                # Zeros: pieces that sum short (pitch shifting) left the end uninitialised.
                out = np.zeros((total,) + piece.shape[1:], dtype=piece.dtype)
            out[start:start + piece.shape[0]] = piece[:total - start]
        if out is None:
            return audio[:n]
        return out[latency:latency + n]

    def _block_latency(self, sample_rate: float, audio: np.ndarray, block: int) -> int:
        """How many frames later the plugin's output comes when run in ``block``-frame
        pieces with its state carried, against one whole call (which pedalboard
        compensates). Measured once per plugin and shape; 0 when it cannot be told."""
        channels = 1 if audio.ndim == 1 else audio.shape[1]
        key = ("latency", type(self.plugin).__name__, int(sample_rate), channels, audio.ndim, block)
        verdicts = self._verdicts()
        lag = verdicts.get(key)
        if lag is None:
            lag = 0
            try:
                rng = np.random.default_rng(11)
                length = MAX_BLOCK_LATENCY * 2 + block
                shape = (length,) + (() if audio.ndim == 1 else (channels,))
                probe = (rng.standard_normal(shape) * 0.3).astype(np.float32)
                whole = np.asarray(self.plugin.process(probe, sample_rate, reset=True))
                pieces = np.concatenate(
                    [self.plugin.process(probe[s:s + block], sample_rate, reset=(s == 0))
                     for s in range(0, length, block)], axis=0)
                a = (pieces if pieces.ndim == 1 else pieces[:, 0]).astype(np.float64)
                b = (whole if whole.ndim == 1 else whole[:, 0]).astype(np.float64)
                size = 1 << int(np.ceil(np.log2(len(a) + len(b))))
                corr = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
                corr = corr[:MAX_BLOCK_LATENCY + 1]
                best = int(np.argmax(corr))
                norm = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
                # Only a clear match counts as a delay: an effect that is not a delayed
                # copy of itself (pitch shifting, modulation) is left alone.
                if norm > 0 and corr[best] / norm > 0.5:
                    lag = best
            except (RuntimeError, ValueError) as exc:
                if "main thread" in str(exc) or "1-channel" in str(exc):
                    raise                       # wrong thread / mono: retried by _run / _mono_safe
            except Exception:  # noqa: BLE001 - when in doubt, no shift
                lag = 0
            try:
                self.plugin.reset()
            except RuntimeError:
                pass
            verdicts[key] = lag
        return int(lag)

    def process(self, audio: np.ndarray, sample_rate: float) -> np.ndarray:
        return self._mono_safe(lambda a: self._run(lambda: self._process(a, sample_rate)), audio)

    def _process(self, audio: np.ndarray, sample_rate: float) -> np.ndarray:
        n = audio.shape[0]
        if n <= CHUNK_FRAMES * 2 or not self._chunk_safe(sample_rate, audio):
            return self.plugin.process(audio, sample_rate, reset=True)
        out = None
        for i, start in enumerate(range(0, n, CHUNK_FRAMES)):
            piece = self.plugin.process(audio[start:start + CHUNK_FRAMES], sample_rate, reset=(i == 0))
            if out is None:
                out = np.empty((n,) + piece.shape[1:], dtype=piece.dtype)
            out[start:start + piece.shape[0]] = piece
        return out

    def _chunk_safe(self, sample_rate: float, audio: np.ndarray) -> bool:
        channels = 1 if audio.ndim == 1 else audio.shape[1]
        key = (type(self.plugin).__name__, int(sample_rate), channels, audio.ndim)
        verdicts = self._verdicts()
        safe = verdicts.get(key)
        if safe is None:
            try:
                rng = np.random.default_rng(7)
                shape = (CHUNK_FRAMES * 3 + 123,) + (() if audio.ndim == 1 else (channels,))
                probe = (rng.standard_normal(shape) * 0.1).astype(np.float32)
                whole = self.plugin.process(probe, sample_rate, reset=True)
                pieces = [self.plugin.process(probe[s:s + CHUNK_FRAMES], sample_rate, reset=(s == 0))
                          for s in range(0, probe.shape[0], CHUNK_FRAMES)]
                joined = np.concatenate(pieces, axis=0)
                safe = joined.shape == whole.shape and bool(np.allclose(joined, whole, atol=1e-6))
            except (RuntimeError, ValueError) as exc:
                if "main thread" in str(exc) or "1-channel" in str(exc):
                    raise                       # wrong thread / mono: retried by _run / _mono_safe
                safe = False
            except Exception:  # noqa: BLE001 - when in doubt, one piece
                safe = False
            try:
                self.plugin.reset()
            except RuntimeError:
                pass
            verdicts[key] = safe
        return safe


def _pb(cls: type, mapping: dict[str, str] | None = None) -> Callable[[dict], Processor]:
    """Build a factory that constructs ``cls`` from a params dict."""
    def factory(params: dict[str, Any]) -> Processor:
        kwargs = {}
        for key, value in params.items():
            attr = (mapping or {}).get(key, key)
            kwargs[attr] = value
        made = PedalboardProcessor(cls(**kwargs))
        made.param_map = dict(mapping or {})
        return made
    return factory


# --------------------------------------------------------------------------
# Custom processors
# --------------------------------------------------------------------------
def _crossover(audio: np.ndarray, sr: float, freq: float) -> tuple[np.ndarray, np.ndarray]:
    """Split into (low, high) with a true 4th-order Linkwitz-Riley pair.

    Two 2nd-order Butterworths in series on each side. A single 4th-order
    Butterworth pair, which this used to be, is in phase at the crossover and
    sums to +3 dB there -- so a de-esser that was not compressing at all
    boosted the very band it exists to tame.
    """
    nyq = sr * 0.5
    wn = float(np.clip(freq / nyq, 1e-4, 0.999))
    # float32 sections on purpose: `sosfilt` promotes its *output* to the
    # coefficients' dtype, so float64 ones hand back 92 MB of float64 where
    # 46 MB of float32 would do on a 60 s mono part at 192 kHz -- twice the
    # memory traffic for rounding 100 dB below the signal. Measured over the
    # whole de-esser: 638 ms -> 490 ms, largest sample difference 5.0e-7
    # against a signal rms of 0.04.
    low_sos = butter(2, wn, btype="low", output="sos").astype(np.float32)
    high_sos = butter(2, wn, btype="high", output="sos").astype(np.float32)
    low = sosfilt(low_sos, sosfilt(low_sos, audio, axis=0), axis=0)
    high = sosfilt(high_sos, sosfilt(high_sos, audio, axis=0), axis=0)
    return low.astype(np.float32), high.astype(np.float32)


try:                                     # numba comes in with librosa
    from numba import njit as _njit
except ImportError:                      # pragma: no cover - fallback path
    def _njit(*_a, **_k):
        def wrap(fn):
            return fn
        return wrap


@_njit(cache=True, fastmath=True, nogil=True)  # nogil: a song-length envelope must not stall playback
def _follow(mag, a_att, a_rel, out):     # pragma: no cover - compiled
    frames, channels = mag.shape
    for c in range(channels):
        env = 0.0
        for i in range(frames):
            sample = mag[i, c]
            coeff = a_att if sample > env else a_rel
            env = coeff * env + (1.0 - coeff) * sample
            out[i, c] = env
    return out


def _envelope(x: np.ndarray, sr: float, attack_ms: float, release_ms: float) -> np.ndarray:
    """One-pole peak follower, per channel.

    Sequential by nature, so it runs through numba -- a four-minute song at
    192 kHz is 46 million iterations and pure Python would take minutes.
    """
    mag = np.abs(np.asarray(x, dtype=np.float32))
    if mag.ndim == 1:
        mag = mag[:, None]
    a_att = np.float32(np.exp(-1.0 / max(1e-6, sr * attack_ms / 1000.0)))
    a_rel = np.float32(np.exp(-1.0 / max(1e-6, sr * release_ms / 1000.0)))
    return _follow(mag, a_att, a_rel, np.empty_like(mag))


def _downward_gain(env: np.ndarray, threshold_db: float, ratio: float) -> np.ndarray:
    """Gain reduction for a downward compressor, from a *linear* envelope.

    ``(env / thr) ** (1/ratio - 1)`` is algebraically the dB round trip this
    used to do -- ``20*log10(env)``, subtract the threshold, clamp at zero,
    ``10 ** (x/20)`` -- and it is the same curve to 1.2e-7. The round trip built
    three song-length float64 temporaries per band and paid for the expensive
    part on every sample; this one is float32 and touches only the samples
    actually over the threshold. Measured on a 60 s mono part at 192 kHz:
    258 ms -> 167 ms for the gain maths alone.
    """
    thr = np.float32(10.0 ** (threshold_db / 20.0))
    exponent = np.float32(1.0 / max(1.0, float(ratio)) - 1.0)
    # Whole-array operations only: boolean-mask indexing holds the interpreter lock for its whole
    # (song-length) run, which stalled the audio callback; ufuncs release it. Same values per sample.
    over = env > thr
    if not over.any():
        return np.ones(env.shape, dtype=np.float32)
    ratio_ = np.divide(env, thr, dtype=np.float32)
    np.maximum(ratio_, np.float32(1.0), out=ratio_)  # under the threshold -> 1 -> gain 1
    np.power(ratio_, exponent, out=ratio_)
    return np.where(over, ratio_, np.float32(1.0)).astype(np.float32, copy=False)


class DeEsser:
    """Frequency-selective compressor for sibilance.

    The high band is compressed while the low band passes untouched, which is
    what stops a bright close-mic'd vocal from spitting without dulling it.
    """

    def __init__(self, frequency: float, threshold_db: float, ratio: float,
                 release_ms: float) -> None:
        self.frequency = frequency
        self.threshold_db = threshold_db
        self.ratio = max(1.0, ratio)
        self.release_ms = release_ms

    def process(self, audio: np.ndarray, sample_rate: float) -> np.ndarray:
        x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        if x.shape[0] < x.shape[1]:
            x = x.T
            transposed = True
        else:
            transposed = False

        low, high = _crossover(x, sample_rate, self.frequency)
        env = _envelope(high, sample_rate, 1.0, self.release_ms)
        gain = _downward_gain(env, self.threshold_db, self.ratio)
        out = low + high * gain
        return out.T if transposed else out


class MultibandCompressor:
    """Three-band compressor -- the workhorse of a choral master."""

    def __init__(self, low_freq: float, high_freq: float,
                 low_threshold_db: float, mid_threshold_db: float, high_threshold_db: float,
                 ratio: float, attack_ms: float, release_ms: float,
                 makeup_db: float) -> None:
        self.low_freq = low_freq
        self.high_freq = high_freq
        self.thresholds = (low_threshold_db, mid_threshold_db, high_threshold_db)
        self.ratio = max(1.0, ratio)
        self.attack_ms = attack_ms
        self.release_ms = release_ms
        self.makeup_db = makeup_db

    def process(self, audio: np.ndarray, sample_rate: float) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        transposed = x.ndim > 1 and x.shape[0] < x.shape[1]
        if transposed:
            x = x.T
        if x.ndim == 1:
            x = x[:, None]

        low, rest = _crossover(x, sample_rate, self.low_freq)
        mid, high = _crossover(rest, sample_rate, self.high_freq)

        out = np.zeros_like(x)
        for band, threshold in zip((low, mid, high), self.thresholds):
            env = _envelope(band, sample_rate, self.attack_ms, self.release_ms)
            out += band * _downward_gain(env, threshold, self.ratio)

        out *= float(10.0 ** (self.makeup_db / 20.0))
        return out.T if transposed else out


class SidechainDynamics(PedalboardProcessor):
    """pedalboard's Compressor / NoiseGate, plus a sidechain input.

    Without a sidechain this *is* the pedalboard plugin, exactly as before. With one, the same
    JUCE algorithm runs in :mod:`.dynamics` with its envelope taken from the sidechain and the gain
    applied to ``audio`` -- identical to pedalboard when the sidechain is ``audio`` itself.
    """

    accepts_sidechain = True

    def __init__(self, kind: str, threshold_db: float, ratio: float, attack_ms: float,
                 release_ms: float) -> None:
        cls = pb.Compressor if kind == "compressor" else pb.NoiseGate
        super().__init__(cls(threshold_db=threshold_db, ratio=ratio, attack_ms=attack_ms,
                             release_ms=release_ms))
        self.kind = kind
        self.threshold_db = float(threshold_db)
        self.ratio = max(1.0, float(ratio))
        self.attack_ms = float(attack_ms)
        self.release_ms = float(release_ms)

    def process(self, audio: np.ndarray, sample_rate: float,
                sidechain: np.ndarray | None = None) -> np.ndarray:
        if sidechain is None:
            return super().process(audio, sample_rate)
        from .dynamics import process_sidechain
        return process_sidechain(self.kind, audio, sidechain, sample_rate, self.threshold_db,
                                 self.ratio, self.attack_ms, self.release_ms)


def _dynamics(kind: str) -> Callable[[dict], Processor]:
    def factory(p: dict[str, Any]) -> Processor:
        return SidechainDynamics(kind, p["threshold_db"], p["ratio"], p["attack_ms"], p["release_ms"])
    return factory


def _sidechain_param() -> ParamSpec:
    return ParamSpec(SIDECHAIN_PARAM, "Sidechain", 0, 0, "", "source")


class WidthProcessor:
    """Mid/side width control -- the safe way to spread a stacked choir."""

    def __init__(self, width: float) -> None:
        self.width = float(np.clip(width, 0.0, 2.0))

    def process(self, audio: np.ndarray, sample_rate: float) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        transposed = x.ndim > 1 and x.shape[0] < x.shape[1]
        if transposed:
            x = x.T
        if x.ndim == 1 or x.shape[1] < 2:
            return x.T if transposed else x
        mid = (x[:, 0] + x[:, 1]) * np.float32(0.5)
        side = (x[:, 0] - x[:, 1]) * np.float32(0.5 * self.width)
        # Written into one preallocated array. `column_stack([mid+side, mid-side])
        # .astype(float32)` allocated a temporary per channel, a third for the
        # stack and a fourth for the cast -- the same four-allocation pattern
        # `_mix_down` was rewritten to remove, and Stereo Width sits in the
        # shipped "Choir blend" bus preset, so it runs over the full-length bus
        # buffer on every render: 121 ms -> 84 ms on a 64 s stereo buffer at
        # 192 kHz, sample-identical.
        out = np.empty((x.shape[0], 2), dtype=np.float32)
        np.add(mid, side, out=out[:, 0])
        np.subtract(mid, side, out=out[:, 1])
        return out.T if transposed else out


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
def _p(key, label, lo, hi, default, unit="", step=0.1, log=False) -> ParamSpec:
    return ParamSpec(key, label, lo, hi, default, unit, step, log)


REGISTRY: dict[str, EffectSpec] = {}


def register(spec: EffectSpec) -> EffectSpec:
    REGISTRY[spec.key] = spec
    return spec


register(EffectSpec(
    "gain", "Gain", "Utility",
    (_p("gain_db", "Gain", -60, 24, 0.0, "dB"),),
    _pb(pb.Gain),
    "Level trim.",
))

register(EffectSpec(
    "eq", "Parametric EQ", "EQ",
    tuple(
        ParamSpec(key, label, lo, hi, default, unit, step, log, choices)
        for key, label, lo, hi, default, unit, step, log, choices in eq.param_table()
    ),
    lambda params: eq.ParametricEq(params),
    "Six bands with a curve you can drag. Pull a region of the spectrum up or "
    "down, or grab a band and move it.",
))

register(EffectSpec(
    "highpass", "High-pass", "EQ",
    (_p("cutoff_frequency_hz", "Frequency", 20, 1000, 80.0, "Hz", 1, True),),
    _pb(pb.HighpassFilter),
    "Removes rumble, plosives and desk noise. Put one on every vocal.",
))

register(EffectSpec(
    "lowpass", "Low-pass", "EQ",
    (_p("cutoff_frequency_hz", "Frequency", 500, 20000, 16000.0, "Hz", 1, True),),
    _pb(pb.LowpassFilter),
))

register(EffectSpec(
    "peak_eq", "Peak EQ", "EQ",
    (
        _p("cutoff_frequency_hz", "Frequency", 30, 18000, 1000.0, "Hz", 1, True),
        _p("gain_db", "Gain", -24, 24, 0.0, "dB"),
        _p("q", "Q", 0.1, 12.0, 1.0),
    ),
    _pb(pb.PeakFilter),
))

register(EffectSpec(
    "low_shelf", "Low Shelf", "EQ",
    (
        _p("cutoff_frequency_hz", "Frequency", 30, 1000, 200.0, "Hz", 1, True),
        _p("gain_db", "Gain", -24, 24, 0.0, "dB"),
        _p("q", "Q", 0.1, 4.0, 0.7),
    ),
    _pb(pb.LowShelfFilter),
))

register(EffectSpec(
    "high_shelf", "High Shelf", "EQ",
    (
        _p("cutoff_frequency_hz", "Frequency", 1000, 18000, 8000.0, "Hz", 1, True),
        _p("gain_db", "Gain", -24, 24, 0.0, "dB"),
        _p("q", "Q", 0.1, 4.0, 0.7),
    ),
    _pb(pb.HighShelfFilter),
))

register(EffectSpec(
    "gate", "Noise Gate", "Dynamics",
    (
        _p("threshold_db", "Threshold", -90, 0, -55.0, "dB"),
        _p("ratio", "Ratio", 1, 20, 6.0, ":1"),
        _p("attack_ms", "Attack", 0.1, 100, 1.0, "ms"),
        _p("release_ms", "Release", 5, 2000, 120.0, "ms"),
    ),
    _dynamics("gate"),
    "Silences the gaps between phrases, so twenty stacked tracks stay clean.",
    routing=(_sidechain_param(),),
))

register(EffectSpec(
    "compressor", "Compressor", "Dynamics",
    (
        _p("threshold_db", "Threshold", -60, 0, -18.0, "dB"),
        _p("ratio", "Ratio", 1, 20, 3.0, ":1"),
        _p("attack_ms", "Attack", 0.1, 200, 8.0, "ms"),
        _p("release_ms", "Release", 5, 2000, 140.0, "ms"),
    ),
    _dynamics("compressor"),
    routing=(_sidechain_param(),),
))

register(EffectSpec(
    "de_esser", "De-esser", "Dynamics",
    (
        _p("frequency", "Frequency", 2000, 12000, 6500.0, "Hz", 1, True),
        _p("threshold_db", "Threshold", -60, 0, -28.0, "dB"),
        _p("ratio", "Ratio", 1, 20, 4.0, ":1"),
        _p("release_ms", "Release", 5, 500, 60.0, "ms"),
    ),
    lambda p: DeEsser(p["frequency"], p["threshold_db"], p["ratio"], p["release_ms"]),
    "Tames sibilance without dulling the top end.",
))

register(EffectSpec(
    "multiband", "Multiband Compressor", "Dynamics",
    (
        _p("low_freq", "Low/Mid split", 60, 500, 180.0, "Hz", 1, True),
        _p("high_freq", "Mid/High split", 1000, 10000, 4000.0, "Hz", 1, True),
        _p("low_threshold_db", "Low threshold", -60, 0, -20.0, "dB"),
        _p("mid_threshold_db", "Mid threshold", -60, 0, -18.0, "dB"),
        _p("high_threshold_db", "High threshold", -60, 0, -16.0, "dB"),
        _p("ratio", "Ratio", 1, 12, 2.5, ":1"),
        _p("attack_ms", "Attack", 1, 200, 15.0, "ms"),
        _p("release_ms", "Release", 20, 1000, 180.0, "ms"),
        _p("makeup_db", "Makeup", -12, 24, 0.0, "dB"),
    ),
    lambda p: MultibandCompressor(
        p["low_freq"], p["high_freq"], p["low_threshold_db"], p["mid_threshold_db"],
        p["high_threshold_db"], p["ratio"], p["attack_ms"], p["release_ms"], p["makeup_db"],
    ),
))

register(EffectSpec(
    "limiter", "Limiter", "Dynamics",
    (
        _p("threshold_db", "Threshold", -30, 0, -2.0, "dB"),
        _p("release_ms", "Release", 5, 1000, 120.0, "ms"),
    ),
    _pb(pb.Limiter),
))

register(EffectSpec(
    "brickwall", "Brickwall Limiter", "Mastering",
    (
        _p("ceiling_db", "Ceiling", -12, 0, -1.0, "dB"),
        _p("release_ms", "Release", 1, 500, 100.0, "ms"),
        _p("lookahead_ms", "Lookahead", 0.1, 20, 5.0, "ms"),
    ),
    _pb(pb.BrickwallLimiter),
    "Final ceiling. Nothing gets past this.",
))

register(EffectSpec(
    "reverb", "Reverb", "Space",
    (
        _p("room_size", "Size", 0, 1, 0.45),
        _p("damping", "Damping", 0, 1, 0.5),
        _p("wet_level", "Wet", 0, 1, 0.18),
        _p("dry_level", "Dry", 0, 1, 1.0),
        _p("width", "Width", 0, 1, 1.0),
    ),
    _pb(pb.Reverb),
))

register(EffectSpec(
    "convolution", "Convolution Reverb", "Space",
    (
        ParamSpec("impulse_response", "Impulse response", 0, 0, "", "file"),
        _p("mix", "Mix", 0, 1, 0.25),
    ),
    lambda p: PedalboardProcessor(
        pb.Convolution(str(p.get("impulse_response") or ""), float(p.get("mix", 0.25)))
    ),
    "Load a hall or church IR for a real space.",
))

register(EffectSpec(
    "delay", "Delay", "Space",
    (
        _p("delay_seconds", "Time", 0.001, 4.0, 0.28, "s", 0.001),
        _p("feedback", "Feedback", 0, 0.95, 0.25),
        _p("mix", "Mix", 0, 1, 0.2),
    ),
    _pb(pb.Delay),
))

register(EffectSpec(
    "chorus", "Chorus", "Modulation",
    (
        _p("rate_hz", "Rate", 0.05, 10, 0.8, "Hz"),
        _p("depth", "Depth", 0, 1, 0.25),
        _p("centre_delay_ms", "Delay", 1, 50, 12.0, "ms"),
        _p("feedback", "Feedback", -0.95, 0.95, 0.0),
        _p("mix", "Mix", 0, 1, 0.3),
    ),
    _pb(pb.Chorus),
))

register(EffectSpec(
    "phaser", "Phaser", "Modulation",
    (
        _p("rate_hz", "Rate", 0.05, 10, 1.0, "Hz"),
        _p("depth", "Depth", 0, 1, 0.5),
        _p("centre_frequency_hz", "Centre", 100, 8000, 1300.0, "Hz", 1, True),
        _p("feedback", "Feedback", -0.95, 0.95, 0.0),
        _p("mix", "Mix", 0, 1, 0.3),
    ),
    _pb(pb.Phaser),
))

register(EffectSpec(
    "pitch_shift", "Pitch Shift", "Pitch",
    (_p("semitones", "Semitones", -24, 24, 0.0, "st", 0.01),),
    _pb(pb.PitchShift),
    "For octave doubles and detuned thickening.",
))

register(EffectSpec(
    "width", "Stereo Width", "Utility",
    (_p("width", "Width", 0, 2, 1.0),),
    lambda p: WidthProcessor(p["width"]),
))

register(EffectSpec(
    "distortion", "Distortion", "Colour",
    (_p("drive_db", "Drive", 0, 40, 6.0, "dB"),),
    _pb(pb.Distortion),
))

register(EffectSpec(
    "clipping", "Clipper", "Colour",
    (_p("threshold_db", "Threshold", -30, 0, -3.0, "dB"),),
    _pb(pb.Clipping),
))



# --------------------------------------------------------------------------
# Acapella Studio's own voice effects (voxfx.py; C++ twins in engine/fx/StrataFx.cpp)
# --------------------------------------------------------------------------
def _choice(key, label, choices, default) -> ParamSpec:
    return ParamSpec(key, label, 0, 0, default, "", 0.1, False, tuple(choices))


def _vox(cls_name: str) -> Callable[[dict], Processor]:
    def factory(params: dict[str, Any]) -> Processor:
        from . import voxfx

        return getattr(voxfx, cls_name)(params)
    return factory


register(EffectSpec(
    "ensemble", "Ensemble", "Modulation",
    (
        _p("rate_hz", "Rate", 0.05, 5, 0.6, "Hz", 0.01),
        _p("depth_ms", "Depth", 0, 10, 3.0, "ms"),
        _p("delay_ms", "Delay", 5, 40, 14.0, "ms"),
        _p("spread", "Spread", 0, 1, 0.8),
        _p("mix", "Mix", 0, 1, 0.5),
    ),
    _vox("Ensemble"),
    "Three detuned copies of the voice, spread across the stereo field: one singer "
    "becomes a small section.",
))

register(EffectSpec(
    "flanger", "Flanger", "Modulation",
    (
        _p("rate_hz", "Rate", 0.02, 5, 0.25, "Hz", 0.01),
        _p("depth", "Depth", 0, 1, 0.7),
        _p("delay_ms", "Delay", 0.5, 10, 2.5, "ms"),
        _p("feedback", "Feedback", -0.95, 0.95, 0.5),
        _p("mix", "Mix", 0, 1, 0.5),
    ),
    _vox("Flanger"),
    "A very short sweeping delay fed back on itself: the jet-plane swoosh.",
))

register(EffectSpec(
    "saturator", "Saturator", "Colour",
    (
        _p("drive_db", "Drive", 0, 36, 12.0, "dB"),
        _choice("character", "Character", ("tape", "tube", "fuzz"), "tape"),
        _p("tone", "Tone", -1, 1, 0.0),
        _p("output_db", "Output", -24, 12, 0.0, "dB"),
        _p("mix", "Mix", 0, 1, 1.0),
    ),
    _vox("Saturator"),
    "Warmth and grit: tape rounds the peaks, tube adds even harmonics, fuzz squares "
    "them off. Tone tilts it darker or brighter.",
))

register(EffectSpec(
    "harmonizer", "Harmonizer", "Pitch",
    (
        _p("voice1_st", "Voice 1", -24, 24, 4.0, "st", 1),
        _p("voice1_db", "Voice 1 level", -48, 6, -6.0, "dB"),
        _p("voice2_st", "Voice 2", -24, 24, 7.0, "st", 1),
        _p("voice2_db", "Voice 2 level", -48, 6, -9.0, "dB"),
        _p("dry_db", "Dry", -48, 6, 0.0, "dB"),
        _p("window_ms", "Grain", 20, 120, 60.0, "ms"),
    ),
    _vox("Harmonizer"),
    "Adds two pitch-shifted copies of the voice at fixed intervals: an instant third "
    "and fifth, or an octave double. At -48 dB a voice is off.",
))

register(EffectSpec(
    "vocoder", "Vocoder", "Pitch",
    (
        _p("bands", "Bands", 8, 32, 16.0, "", 1),
        _p("low_hz", "Low", 60, 400, 120.0, "Hz", 1, True),
        _p("high_hz", "High", 2000, 12000, 8000.0, "Hz", 1, True),
        _p("attack_ms", "Attack", 0.5, 50, 5.0, "ms"),
        _p("release_ms", "Release", 10, 500, 60.0, "ms"),
        _p("noise", "Noise", 0, 1, 0.1),
        _p("carrier_hz", "Carrier", 40, 400, 110.0, "Hz", 1, True),
        _p("output_db", "Output", -24, 24, 0.0, "dB"),
    ),
    _vox("Vocoder"),
    "The voice's words played by another track: choose the track that plays the notes "
    "(a synth or a sampler) under Sidechain. With none it uses its own buzz at Carrier.",
    routing=(_sidechain_param(),),
))

register(EffectSpec(
    "space_reverb", "Reverb (Room / Hall / Plate)", "Space",
    (
        _choice("preset", "Space", ("Room", "Hall", "Plate"), "Hall"),
        _p("size", "Size", 0, 1, 0.7),
        _p("decay_s", "Decay", 0.2, 10, 2.8, "s", 0.01, True),
        _p("predelay_ms", "Pre-delay", 0, 200, 22.0, "ms"),
        _p("damping", "Damping", 0, 1, 0.45),
        _p("width", "Width", 0, 1, 1.0),
        _p("mix", "Mix", 0, 1, 0.22),
    ),
    _vox("Reverb"),
    "A smooth algorithmic reverb. Room is small and close, Hall long and wide, Plate "
    "bright and dense -- the classic vocal reverb.",
))

#: Picking a Space preset in the rack also sets these knobs (voxfx.REVERB_TABLES).
def preset_values(effect_key: str, param_key: str, value) -> dict:
    if effect_key == "space_reverb" and param_key == "preset":
        from .voxfx import REVERB_TABLES

        return dict(REVERB_TABLES.get(value, (None, None, None, {}))[3])
    return {}


CATEGORIES = ("EQ", "Dynamics", "Space", "Modulation", "Pitch", "Colour", "Utility", "Mastering")


def by_category() -> dict[str, list[EffectSpec]]:
    out: dict[str, list[EffectSpec]] = {c: [] for c in CATEGORIES}
    for spec in REGISTRY.values():
        out.setdefault(spec.category, []).append(spec)
    for specs in out.values():
        specs.sort(key=lambda s: s.label)
    return {k: v for k, v in out.items() if v}


def get(key: str) -> EffectSpec | None:
    return REGISTRY.get(key)
