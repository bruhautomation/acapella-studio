"""Beatbox detection: finding hits, telling drums apart, and the grid.

The test sounds deliberately imitate mouths rather than the drum kit -- a
classifier checked against its own output proves nothing -- and every fixture
seeds its own generator, because a shared one made the de-ess tests depend on
how many random numbers other tests had drawn.

Beatboxing is monophonic: a mouth makes one sound at a time. So a pattern here
has at most one sound per step.

What these pin down was measured first (scratchpad/beatbox_calibration.py):
onsets within about a millisecond, 100% of hits on the right sixteenth under
+/-50 ms of human slop at 100 BPM, and 96% on the right drum -- the misses all
at the snare/hi-hat boundary, which is the weak point and the reason a person
can teach it their own sounds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp import beatbox as bb  # noqa: E402
from acapella.dsp import drums  # noqa: E402

SR = 48000
BPM = 100.0
BEAT = 60.0 / BPM
STEP = BEAT / 4.0
LEAD_IN = 0.8


def _env(n: int, decay: float, attack: float = 0.0015) -> np.ndarray:
    t = np.arange(n) / SR
    e = np.exp(-t / decay)
    ramp = max(1, int(attack * SR))
    e[:ramp] *= np.linspace(0.0, 1.0, ramp)
    return e


def mouth_kick(rng) -> np.ndarray:
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    thump = np.sin(2 * np.pi * rng.uniform(65, 95) * t) * _env(n, 0.05)
    return thump + rng.standard_normal(n) * _env(n, 0.003) * 0.3


def mouth_snare(rng) -> np.ndarray:
    n = int(0.15 * SR)
    sos = butter(2, [rng.uniform(600, 900), rng.uniform(3800, 4600)],
                 btype="band", fs=SR, output="sos")
    burst = sosfilt(sos, rng.standard_normal(n)) * _env(n, 0.05)
    return burst + np.sin(2 * np.pi * 170 * np.arange(n) / SR) * _env(n, 0.02) * 0.15


def mouth_hat(rng) -> np.ndarray:
    n = int(0.07 * SR)
    sos = butter(4, rng.uniform(4500, 6000), btype="high", fs=SR, output="sos")
    return sosfilt(sos, rng.standard_normal(n)) * _env(n, rng.uniform(0.012, 0.022))


def mouth_open(rng) -> np.ndarray:
    n = int(0.28 * SR)
    sos = butter(4, rng.uniform(4000, 5500), btype="high", fs=SR, output="sos")
    held = np.ones(n)
    fall = int(0.08 * SR)
    held[-fall:] = np.linspace(1.0, 0.0, fall)
    return sosfilt(sos, rng.standard_normal(n)) * held * _env(n, 0.5)


MOUTHS = {"kick": mouth_kick, "snare": mouth_snare, "hat": mouth_hat,
          "open_hat": mouth_open}

GROOVE = {
    0: "kick", 2: "hat", 4: "snare", 6: "hat",
    8: "kick", 10: "kick", 12: "snare", 14: "open_hat",
    16: "kick", 18: "hat", 20: "snare", 22: "hat",
    24: "kick", 26: "hat", 28: "snare", 30: "open_hat",
}


def perform(groove=GROOVE, jitter_ms: float = 0.0, seed: int = 7,
            step: float = STEP, level=(0.35, 0.9)):
    """A beatboxed performance: (audio, [(true time, step, lane)])."""
    rng = np.random.default_rng(seed)
    total = int((LEAD_IN + (max(groove) + 2) * step + 0.6) * SR)
    audio = rng.standard_normal(total) * 0.0015
    truth = []
    for index, lane in sorted(groove.items()):
        sound = MOUTHS[lane](rng)
        sound = sound / (np.max(np.abs(sound)) + 1e-9) * rng.uniform(*level)
        when = LEAD_IN + index * step + rng.uniform(-jitter_ms, jitter_ms) / 1000.0
        start = int(when * SR)
        end = min(total, start + sound.size)
        audio[start:end] += sound[: end - start]
        truth.append((when, index, lane))
    return audio.astype(np.float32), truth


def matched(hits, when: float, within: float = STEP / 2):
    if not hits:
        return None
    nearest = min(hits, key=lambda h: abs(h.time - when))
    return nearest if abs(nearest.time - when) <= within else None


# --------------------------------------------------------------------------
# Finding the hits
# --------------------------------------------------------------------------
def test_every_hit_is_found_once():
    audio, truth = perform()
    hits = bb.detect_hits(audio, SR)
    assert len(hits) == len(truth)


def test_onsets_are_placed_within_a_couple_of_milliseconds():
    """Quantizing is only as good as where the hit is said to start."""
    audio, truth = perform()
    hits = bb.detect_hits(audio, SR)
    errors = [abs(matched(hits, when).time - when) * 1000.0 for when, _s, _l in truth]
    assert max(errors) < 3.0, f"worst onset error {max(errors):.1f} ms"


def test_a_ringing_open_hat_is_one_hit_not_several():
    rng = np.random.default_rng(3)
    audio = np.zeros(int(1.0 * SR), dtype=np.float32)
    sound = mouth_open(rng)
    audio[int(0.2 * SR):int(0.2 * SR) + sound.size] += (sound * 0.8).astype(np.float32)
    assert len(bb.detect_hits(audio, SR)) == 1


def test_a_soft_hat_right_after_a_loud_kick_is_still_found():
    """The reason for a transient detector of its own.

    The sung-note detector ignores level changes under 3 dB so that vibrato
    cannot shatter a held note. That same caution would swallow a quiet "ts"
    landing in the tail of a loud "b".
    """
    rng = np.random.default_rng(5)
    audio = np.zeros(int(1.2 * SR), dtype=np.float32)
    kick = mouth_kick(rng)
    hat = mouth_hat(rng)
    k0, h0 = int(0.2 * SR), int((0.2 + STEP) * SR)
    audio[k0:k0 + kick.size] += (kick / np.max(np.abs(kick)) * 0.9).astype(np.float32)
    audio[h0:h0 + hat.size] += (hat / np.max(np.abs(hat)) * 0.15).astype(np.float32)

    hits = bb.detect_hits(audio, SR)
    assert len(hits) == 2, [h.time for h in hits]
    assert hits[1].lane == "hat"


def test_room_noise_alone_is_not_a_hit():
    rng = np.random.default_rng(9)
    audio = (rng.standard_normal(SR) * 0.002).astype(np.float32)
    assert bb.detect_hits(audio, SR) == []


def test_a_hit_on_the_very_first_sample_is_found():
    """Trimming the latency off a take can land exactly on the first "b".

    Measured before the fix: a kick 0, 1 or 5 ms into the audio was missed
    outright, because the first frames had no quieter moment before them to
    rise out of. Found only from 20 ms in.
    """
    rng = np.random.default_rng(1)
    kick = mouth_kick(rng)
    for lead_ms in (0, 1, 5):
        audio = np.zeros(SR, dtype=np.float32)
        start = int(lead_ms / 1000.0 * SR)
        audio[start:start + kick.size] += (kick / np.max(np.abs(kick)) * 0.7).astype(np.float32)
        hits = bb.detect_hits(audio, SR)
        assert hits and hits[0].lane == "kick", f"missed a kick {lead_ms} ms in"
        assert abs(hits[0].time - lead_ms / 1000.0) < 0.003


def test_a_take_that_starts_in_room_noise_has_no_false_hit_at_zero():
    """What padding the signal with silence would have got wrong.

    The jump from digital silence into ordinary room noise is itself a large
    rise, so that fix would report a hit at the start of every real recording.
    """
    rng = np.random.default_rng(2)
    audio = (rng.standard_normal(SR) * 0.003).astype(np.float32)
    kick = mouth_kick(rng)
    start = int(0.5 * SR)
    audio[start:start + kick.size] += (kick / np.max(np.abs(kick)) * 0.7).astype(np.float32)
    hits = bb.detect_hits(audio, SR)
    assert len(hits) == 1, [round(h.time, 4) for h in hits]
    assert abs(hits[0].time - 0.5) < 0.005


def test_silence_is_not_a_hit():
    assert bb.detect_hits(np.zeros(SR, dtype=np.float32), SR) == []
    assert bb.detect_hits(np.zeros(10, dtype=np.float32), SR) == []


def test_stereo_input_is_handled():
    audio, truth = perform()
    stereo = np.column_stack([audio, audio * 0.5])
    assert len(bb.detect_hits(stereo, SR)) == len(truth)


# --------------------------------------------------------------------------
# Telling drums apart
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lane", ["kick", "snare", "hat", "open_hat"])
def test_each_mouth_sound_is_heard_as_its_drum(lane):
    rng = np.random.default_rng(11)
    audio = np.zeros(int(1.0 * SR), dtype=np.float32)
    sound = MOUTHS[lane](rng)
    start = int(0.25 * SR)
    audio[start:start + sound.size] += (sound / np.max(np.abs(sound)) * 0.8).astype(np.float32)

    hits = bb.detect_hits(audio, SR)
    assert len(hits) == 1
    assert hits[0].lane == lane


def test_a_whole_groove_is_mostly_right():
    """Measured at 96% across ten performances; hold the line at 90%."""
    right = total = 0
    for seed in range(6):
        audio, truth = perform(jitter_ms=30.0, seed=200 + seed)
        hits = bb.detect_hits(audio, SR)
        for when, _step, lane in truth:
            hit = matched(hits, when)
            right += bool(hit and hit.lane == lane)
            total += 1
    assert right / total >= 0.9, f"only {right}/{total} on the right drum"


def test_open_and_closed_hats_are_told_apart_by_how_long_they_ring():
    short = bb.HitFeatures(low_share=0.0, centroid=12000.0, decay=0.04, peak=0.5)
    long = bb.HitFeatures(low_share=0.0, centroid=12000.0, decay=0.30, peak=0.5)
    assert bb.classify(short)[0] == "hat"
    assert bb.classify(long)[0] == "open_hat"


def test_a_clear_case_is_surer_than_a_borderline_one():
    clear = bb.HitFeatures(low_share=0.95, centroid=90.0, decay=0.1, peak=0.8)
    edge = bb.HitFeatures(low_share=bb.KICK_LOW_SHARE + 0.01, centroid=400.0,
                          decay=0.1, peak=0.8)
    assert bb.classify(clear)[1] > bb.classify(edge)[1]


def test_velocity_follows_how_hard_it_was_hit():
    audio, truth = perform(level=(0.2, 0.2))
    loud_audio, _ = perform(level=(0.9, 0.9))
    # One performance with a single loud hit at the start.
    audio[: loud_audio.size // 20] = loud_audio[: loud_audio.size // 20]
    hits = bb.detect_hits(audio, SR)
    assert max(h.velocity for h in hits) == pytest.approx(1.0)
    assert all(0.15 <= h.velocity <= 1.0 for h in hits)


# --------------------------------------------------------------------------
# The grid
# --------------------------------------------------------------------------
def test_a_sixteenth_is_a_quarter_of_a_beat():
    """Same meaning as QuantizeSettings.grid_division: notes to a whole note."""
    assert bb.Grid(division=16).step == pytest.approx(0.25)
    assert bb.Grid(division=8).step == pytest.approx(0.5)


def test_full_strength_lands_exactly_on_the_line():
    grid = bb.Grid(division=16, strength=1.0)
    assert grid.quantize(1.07) == pytest.approx(1.0)
    assert grid.quantize(1.19) == pytest.approx(1.25)


def test_no_strength_leaves_the_performance_alone():
    assert bb.Grid(division=16, strength=0.0).quantize(1.07) == pytest.approx(1.07)


def test_half_strength_goes_half_way():
    assert bb.Grid(division=16, strength=0.5).quantize(1.08) == pytest.approx(1.04)


def test_swing_moves_only_the_offbeat_lines():
    grid = bb.Grid(division=16, swing=0.3)
    assert grid.line(0) == pytest.approx(0.0)
    assert grid.line(2) == pytest.approx(0.5), "even lines stay put"
    assert grid.line(1) == pytest.approx(0.25 + 0.25 * 0.3), "odd lines swing late"


def test_a_swung_hit_finds_its_swung_line():
    grid = bb.Grid(division=16, swing=0.4)
    swung = grid.line(1)                       # 0.35 beats
    assert grid.nearest(swung + 0.01) == 1


def test_a_hit_just_before_the_downbeat_belongs_to_it():
    assert bb.Grid(division=16).nearest(-0.03) == 0


# --------------------------------------------------------------------------
# End to end: what "quantizing works" actually means
# --------------------------------------------------------------------------
@pytest.mark.parametrize("jitter", [0.0, 25.0, 50.0])
def test_a_sloppy_performance_lands_on_the_right_steps(jitter):
    audio, truth = perform(jitter_ms=jitter, seed=31)
    hits = bb.detect_hits(audio, SR)
    grid = bb.Grid(division=16)
    wrong = []
    for when, step, lane in truth:
        hit = matched(hits, when)
        if hit is None or grid.nearest((hit.time - LEAD_IN) / BEAT) != step:
            wrong.append((step, lane))
    assert not wrong, f"these landed on the wrong step: {wrong}"


def test_slop_beyond_half_a_step_is_honestly_ambiguous():
    """Past half a sixteenth a hit really is nearer the next line.

    Pinned so nobody mistakes this for a bug and "fixes" quantizing into
    guessing: at 160 BPM a sixteenth is 94 ms, and a hit 60 ms late is closer
    to the following step than its own.
    """
    fast = 60.0 / 160.0 / 4.0
    grid = bb.Grid(division=16)
    late = (4 * fast + 0.060) / (60.0 / 160.0)
    assert grid.nearest(late) == 5


# --------------------------------------------------------------------------
# The kit
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lane", drums.LANES)
def test_every_drum_sounds(lane):
    sound = drums.voice(lane, SR)
    assert sound.size > 0
    assert np.all(np.isfinite(sound))
    assert 0.5 < float(np.max(np.abs(sound))) <= 0.91


def test_a_drum_is_the_same_every_time():
    assert drums.voice("snare", SR) is drums.voice("snare", SR)


def test_a_shared_drum_cannot_be_damaged_in_place():
    """Every hit of every pattern shares the one array."""
    with pytest.raises(ValueError):
        drums.voice("kick", SR)[0] = 1.0


def test_drums_are_made_at_the_songs_own_rate():
    assert drums.voice("kick", 96000).size == pytest.approx(
        drums.voice("kick", 48000).size * 2, abs=2
    )


def test_an_unknown_drum_is_refused():
    with pytest.raises(ValueError):
        drums.voice("cowbell", SR)
