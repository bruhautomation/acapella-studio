"""Sidechain input on the built-in Compressor and Noise Gate (acapella/fx/dynamics.py)."""
from __future__ import annotations

import numpy as np
import pedalboard as pb
import pytest

from acapella.core.model import FxChain, FxSlot
from acapella.fx import builtins as bi
from acapella.fx.chain import ChainRuntime, apply_chain
from acapella.fx.dynamics import process_sidechain

SR = 44100


def vocal(seconds: float = 3.0, channels: int = 1, sr: int = SR) -> np.ndarray:
    """A sustained, vowel-like signal: harmonics with vibrato and a slow swell."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    out = np.zeros((n, channels))
    for c in range(channels):
        f0 = 220.0 * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t + c))
        phase = 2 * np.pi * np.cumsum(f0) / sr
        x = sum(np.sin(k * phase) / k for k in range(1, 8))
        out[:, c] = 0.25 * x * (0.7 + 0.3 * np.sin(2 * np.pi * 0.4 * t + c))
    return out.astype(np.float32)


def kick(seconds: float = 3.0, bpm: float = 120.0, sr: int = SR) -> np.ndarray:
    """Decaying low thumps on every beat, silent in between."""
    n = int(sr * seconds)
    out = np.zeros(n)
    period = int(sr * 60.0 / bpm)
    length = int(0.15 * sr)
    tt = np.arange(length) / sr
    thump = 0.9 * np.sin(2 * np.pi * (50 + 80 * np.exp(-tt * 40)) * tt) * np.exp(-tt * 18)
    for start in range(0, n - length, period):
        out[start:start + length] += thump
    return out.astype(np.float32)


#: A vocal level whose peaks stay under the -30 dB thresholds below: unkeyed, those settings leave
#: it alone, so any gain change comes from the key.
QUIET = np.float32(0.05)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def chain_of(name: str, params: dict) -> FxChain:
    return FxChain(slots=[FxSlot(id="s", kind="builtin", name=name, params=dict(params))])


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("sr", [44100, 48000])
@pytest.mark.parametrize("kind,params", [
    ("compressor", (-30.0, 8.0, 1.0, 60.0)),
    ("compressor", (-12.0, 1.6, 30.0, 250.0)),
    ("compressor", (-18.0, 3.0, 0.1, 5.0)),
    ("gate", (-30.0, 10.0, 0.5, 50.0)),
    ("gate", (-55.0, 6.0, 1.0, 120.0)),
])
def test_key_equal_to_main_is_pedalboard(kind, params, sr, channels):
    """The algorithm is JUCE's: keyed by itself it is pedalboard's Compressor / NoiseGate."""
    x = vocal(2.0, channels, sr) + 0.5 * np.repeat(kick(2.0, sr=sr)[:, None], channels, axis=1)
    x[int(0.8 * sr):int(1.1 * sr)] *= 0.001                      # a gap for the gate
    cls = pb.Compressor if kind == "compressor" else pb.NoiseGate
    ref = cls(*params).process(x, sr, reset=True)
    out = process_sidechain(kind, x, x, sr, *params)
    assert out.shape == ref.shape and out.dtype == np.float32
    assert np.max(np.abs(out.astype(np.float64) - ref)) <= 1e-6 * max(1.0, float(np.max(np.abs(ref))))


def test_sidechain_ducking_ducks():
    """A vocal keyed by a kick dips on the beats and recovers between them."""
    v, k = vocal()[:, 0] * QUIET, kick()
    spec = bi.get("compressor")
    proc = spec.factory(spec.sanitise({"threshold_db": -30.0, "ratio": 10.0, "attack_ms": 1.0,
                                       "release_ms": 80.0, "sidechain": "kick"}))
    ducked = proc.process(v[:, None], SR, sidechain=k)
    plain = proc.process(v[:, None], SR)
    gain = np.abs(ducked[:, 0]) / np.maximum(np.abs(v), 1e-6)
    period = int(SR * 0.5)
    on_beat = np.concatenate([gain[s + 200:s + 2000] for s in range(0, len(v) - period, period)])
    between = np.concatenate([gain[s + int(0.4 * SR):s + period] for s in range(0, len(v) - period, period)])
    assert np.median(on_beat) < 0.3, "no ducking on the kick"
    assert np.median(between) > 0.9, "did not recover between kicks"
    assert rms(ducked) < 0.9 * rms(v)
    # the vocal alone sits below the threshold: keyed by itself it does not move
    np.testing.assert_array_equal(plain[:, 0] if plain.ndim == 2 else plain, v)


def test_gate_keyed_opens_only_on_the_key():
    v, k = vocal()[:, 0], kick()
    spec = bi.get("gate")
    proc = spec.factory(spec.sanitise({"threshold_db": -20.0, "ratio": 20.0, "attack_ms": 0.5,
                                       "release_ms": 20.0, "sidechain": "kick"}))
    gated = proc.process(v, SR, sidechain=k)
    assert gated.shape == v.shape
    period = int(SR * 0.5)
    open_ = np.concatenate([gated[s + 200:s + 2000] for s in range(0, len(v) - period, period)])
    shut = np.concatenate([gated[s + int(0.35 * SR):s + period] for s in range(0, len(v) - period, period)])
    assert rms(open_) > 0.5 * rms(v)
    assert rms(shut) < 0.01 * rms(v)
    # ungated, the loud vocal sails through this threshold
    assert rms(proc.process(v, SR)) > 0.9 * rms(v)


def test_stereo_key_is_per_channel_and_mono_key_keys_all():
    v = vocal(2.0, 2) * QUIET
    k = kick(2.0)
    key = np.stack([k, np.zeros_like(k)], axis=1)                # kick on the left only
    params = (-30.0, 10.0, 1.0, 80.0)
    out = process_sidechain("compressor", v, key, SR, *params)
    assert rms(out[:, 0]) < 0.9 * rms(v[:, 0])                   # left ducked
    np.testing.assert_array_equal(out[:, 1], v[:, 1])            # right untouched (silent key)
    mono = process_sidechain("compressor", v, k, SR, *params)
    left_only = process_sidechain("compressor", v[:, :1], k, SR, *params)
    np.testing.assert_array_equal(mono[:, 0], left_only[:, 0])
    assert rms(mono[:, 1]) < 0.9 * rms(v[:, 1])                  # mono key ducks both


def test_stereo_key_on_mono_part_is_averaged():
    v = vocal(1.0, 1)
    k = kick(1.0)
    key = np.stack([k, k * 0.5], axis=1)
    out = process_sidechain("compressor", v, key, SR, -30.0, 8.0, 1.0, 60.0)
    avg = ((key[:, 0] + key[:, 1]) * np.float32(0.5)).astype(np.float32)
    np.testing.assert_array_equal(out, process_sidechain("compressor", v, avg, SR, -30.0, 8.0, 1.0, 60.0))


def test_shapes_and_length_mismatch():
    v = vocal(1.0, 1)[:, 0]
    k = kick(1.0)
    out = process_sidechain("gate", v, k, SR, -30.0, 10.0, 1.0, 50.0)
    assert out.shape == v.shape
    short = process_sidechain("gate", v, k[:1000], SR, -30.0, 10.0, 1.0, 50.0)   # zero-padded key
    assert short.shape == v.shape
    tv = vocal(1.0, 2).T                                          # channels-first in, channels-first out
    assert process_sidechain("compressor", tv, k, SR, -30.0, 4.0, 1.0, 50.0).shape == tv.shape


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["compressor", "gate"])
def test_no_sidechain_is_unchanged(name):
    """sidechain=None (or no "sidechain" param) is exactly the pedalboard plugin, as before."""
    x = vocal(2.0, 2) + 0.4 * kick(2.0)[:, None]
    params = {"threshold_db": -30.0, "ratio": 6.0, "attack_ms": 2.0, "release_ms": 90.0}
    cls = pb.Compressor if name == "compressor" else pb.NoiseGate
    ref = cls(**params).process(x, SR, reset=True)
    np.testing.assert_array_equal(apply_chain(x, SR, chain_of(name, params)), ref)
    np.testing.assert_array_equal(apply_chain(x, SR, chain_of(name, {**params, "sidechain": "kick"})), ref)
    np.testing.assert_array_equal(
        apply_chain(x, SR, chain_of(name, {**params, "sidechain": "kick"}), sidechain=None), ref)
    # a sidechain handed to a slot that did not opt in is ignored
    np.testing.assert_array_equal(apply_chain(x, SR, chain_of(name, params), sidechain=kick(2.0)), ref)


def test_chain_routes_sidechain_only_to_opted_in_slots():
    v, k = vocal()[:, 0] * QUIET, kick()
    keyed = FxChain(slots=[
        FxSlot(id="hp", kind="builtin", name="highpass", params={"cutoff_frequency_hz": 100.0}),
        FxSlot(id="c", kind="builtin", name="compressor",
               params={"threshold_db": -30.0, "ratio": 10.0, "attack_ms": 1.0, "release_ms": 80.0,
                       "sidechain": "kick-track"}),
    ])
    runtime = ChainRuntime.build(keyed)
    assert runtime.sidechain_sources == ["kick-track"]
    plain = runtime.process(v, SR)
    ducked = runtime.process(v, SR, sidechain=k)
    assert rms(ducked) < 0.9 * rms(plain)
    # mapping form: each slot takes its own source, a missing source means unkeyed
    np.testing.assert_array_equal(runtime.process(v, SR, sidechain={"kick-track": k}), ducked)
    np.testing.assert_array_equal(runtime.process(v, SR, sidechain={"other": k}), plain)
    # a disabled keyed slot is not a source
    keyed.slots[1].enabled = False
    assert ChainRuntime.build(keyed).sidechain_sources == []


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["compressor", "gate"])
def test_sidechain_param_survives_sanitise(name):
    spec = bi.get(name)
    assert spec.accepts_sidechain
    assert spec.defaults()[bi.SIDECHAIN_PARAM] == ""
    clean = spec.sanitise({"threshold_db": -20.0, "sidechain": "track-7f3a"})
    assert clean["sidechain"] == "track-7f3a"
    assert clean["threshold_db"] == -20.0
    assert spec.sanitise({})["sidechain"] == ""
    assert spec.sanitise({"sidechain": None})["sidechain"] == ""
    # not drawn as a slider: the rack builds one for every entry of `params`
    assert all(p.key != bi.SIDECHAIN_PARAM for p in spec.params)
    # and the built slot remembers it
    built = ChainRuntime.build(chain_of(name, {"sidechain": "track-7f3a"})).slots[0]
    assert built.sidechain_source == "track-7f3a" and built.error == ""


def test_other_effects_take_no_sidechain():
    for key, spec in bi.REGISTRY.items():
        if key not in ("compressor", "gate", "vocoder"):     # the vocoder's sidechain is its carrier
            assert not spec.accepts_sidechain, key
    built = ChainRuntime.build(chain_of("limiter", {"sidechain": "x"})).slots[0]
    assert built.sidechain_source == ""
