"""Beatbox takes into sounds, hits and a grid: the transcriber on its own.

Every take here is made in the test, so the right answer is known exactly: a
kick, a snare and a hi-hat at a set tempo, a triplet fill, swung eighths, a
quiet hat beside a loud one, a bass line hummed through the drums.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp.beatbox_transcribe import (  # noqa: E402
    choose_beat_grids,
    measure_eighth_swing,
    transcribe,
)

SR = 48000


# --------------------------------------------------------------------------
# Mouth sounds, made to order
# --------------------------------------------------------------------------
def kick(rng, vel=1.0):
    t = np.arange(int(0.18 * SR)) / SR
    sweep = 55 + 90 * np.exp(-t / 0.03)
    return vel * np.sin(2 * np.pi * np.cumsum(sweep) / SR) * np.exp(-t / 0.06)


def snare(rng, vel=1.0):
    t = np.arange(int(0.16 * SR)) / SR
    b, a = butter(2, [700 / (SR / 2), 4000 / (SR / 2)], "band")
    body = 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.03)
    return vel * (body + 0.9 * lfilter(b, a, rng.standard_normal(t.size)) * np.exp(-t / 0.06))


def hat(rng, vel=1.0):
    t = np.arange(int(0.05 * SR)) / SR
    b, a = butter(2, 7000 / (SR / 2), "high")
    return vel * 0.5 * lfilter(b, a, rng.standard_normal(t.size)) * np.exp(-t / 0.012)


def hum(f0, seconds, vel=0.5):
    t = np.arange(int(seconds * SR)) / SR
    wave = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 5))
    return vel * 0.5 * wave * np.minimum(1.0, t / 0.02) * np.minimum(1.0, (seconds - t) / 0.03)


class Take:
    def __init__(self, bpm: float, bars: int, lead: float = 0.5, seed: int = 1):
        self.beat = 60.0 / bpm
        self.lead = lead
        self.rng = np.random.default_rng(seed)
        self.audio = np.zeros(int((lead + bars * 4 * self.beat + 1.0) * SR))

    def at(self, beat: float) -> float:
        return self.lead + beat * self.beat

    def put(self, sound, beat: float) -> None:
        i = int(self.at(beat) * SR)
        self.audio[i:i + sound.size] += sound[: self.audio.size - i]

    def done(self) -> np.ndarray:
        return (self.audio + 0.002 * self.rng.standard_normal(self.audio.size)).astype(np.float32)


def rock(bpm=100.0, bars=4, fill=True, lead=0.5) -> np.ndarray:
    """Kick on 1 and 3, snare on 2 and 4, eighth-note hats; a snare triplet on
    the last beat."""
    take = Take(bpm, bars, lead=lead)
    for k in range(bars * 4):
        last = fill and k == bars * 4 - 1
        if k % 2 == 0:
            take.put(kick(take.rng), k)
        elif not last:
            take.put(snare(take.rng), k)
        if last:
            for third in range(3):
                take.put(snare(take.rng, 0.8), k + third / 3)
        else:
            take.put(hat(take.rng, 0.7), k + 0.5)
    return take.done()


def swung(swing: float, bpm=96.0, bars=4) -> np.ndarray:
    take = Take(bpm, bars, seed=2)
    for k in range(bars * 4):
        take.put(kick(take.rng) if k % 2 == 0 else snare(take.rng), k)
        take.put(hat(take.rng, 0.6), k + swing)
    return take.done()


def by_kind(result):
    return {s.category: s for s in result.sounds}


def hits_of(result, kind: str):
    sound = by_kind(result)[kind]
    return [result.hits[i] for i in sound.hits]


# --------------------------------------------------------------------------
# Sounds
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def straight():
    return transcribe(rock(), SR)


def test_it_hears_how_many_sounds_there_are_and_what_each_is(straight):
    kinds = by_kind(straight)
    assert sorted(kinds) == ["hat", "kick", "snare"]
    assert len(kinds["kick"].hits) == 8
    assert len(kinds["snare"].hits) == 7 + 3, "the backbeat and the fill"
    assert len(kinds["hat"].hits) == 15


def test_every_sound_gets_a_sample_cut_from_the_take(straight):
    for sound in straight.sounds:
        start, end = sound.sample
        assert 0.0 <= start < end <= straight.duration
        assert end - start < 0.5, "one hit, not a stretch of the take"


def test_the_loudest_sound_sits_at_full_level(straight):
    assert max(s.gain_db for s in straight.sounds) == pytest.approx(0.0, abs=0.01)


def test_a_kicks_ring_is_not_mistaken_for_a_hummed_note(straight):
    assert not any(h.tone for h in straight.hits)
    assert not any(s.pitched for s in straight.sounds if s.category in ("bass", "tone"))


def test_a_quiet_hit_is_softer_than_a_loud_one_of_the_same_sound():
    take = Take(100.0, 2)
    for k in range(8):
        take.put(kick(take.rng), k)
        take.put(hat(take.rng, 1.0 if k % 2 == 0 else 0.25), k + 0.5)
    result = transcribe(take.done(), SR)
    hats = sorted(hits_of(result, "hat"), key=lambda h: h.time)
    loud = [h.velocity for h in hats[0::2]]
    soft = [h.velocity for h in hats[1::2]]
    assert min(loud) > max(soft)


# --------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------
def test_it_finds_the_tempo_and_beat_one(straight):
    timing = straight.timing
    assert timing.bpm == pytest.approx(100.0, abs=0.5)
    assert timing.origin == pytest.approx(0.5, abs=0.02), "the first kick is beat one"
    kicks = sorted(h.beat for h in hits_of(straight, "kick"))
    assert kicks == pytest.approx([0, 2, 4, 6, 8, 10, 12, 14], abs=0.05)


def test_a_triplet_fill_gets_a_triplet_grid_and_nothing_else_does(straight):
    assert straight.timing.beat_grids == {15: 3}
    assert straight.timing.division == 16
    assert straight.timing.swing == 0.0


def test_swung_eighths_are_swing_not_sixteenths():
    timing = transcribe(swung(0.6), SR).timing
    assert timing.division == 8
    assert timing.swing == pytest.approx(0.2, abs=0.03)
    assert timing.beat_grids == {}


def test_a_shuffle_is_swung_eighths_not_a_triplet_on_every_beat():
    timing = transcribe(swung(2.0 / 3.0), SR).timing
    assert timing.division == 8
    assert timing.swing == pytest.approx(1.0 / 3.0, abs=0.03)
    assert timing.beat_grids == {}


def test_straight_eighths_do_not_swing():
    timing = transcribe(swung(0.5), SR).timing
    assert timing.swing == 0.0 and timing.division == 16


def test_sloppy_sixteenths_are_not_called_a_fill():
    rng = np.random.default_rng(5)
    beats = np.concatenate([b + np.array([0.0, 0.25, 0.5, 0.75]) for b in range(8)])
    assert choose_beat_grids(beats + rng.normal(0.0, 0.03, beats.size)) == {}


def test_thirty_seconds_only_where_sixteenths_would_stack_two_hits():
    run = np.array([0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
    assert choose_beat_grids(np.concatenate([[0.0, 0.5], 1.0 + run])) == {1: 8}


def test_eighth_swing_needs_a_groove_without_real_sixteenths():
    beats = np.concatenate([[b, b + 0.6, b + 0.25] for b in range(8)])
    assert measure_eighth_swing(beats, {}) is None


# --------------------------------------------------------------------------
# A hummed line
# --------------------------------------------------------------------------
def test_a_bass_line_hummed_through_the_drums_becomes_notes():
    notes = (110.0, 130.81, 146.83, 164.81)              # A2 C3 D3 E3
    take = Take(100.0, 2, seed=3)
    for k in range(8):
        take.put(kick(take.rng) if k % 2 == 0 else snare(take.rng), k)
        take.put(hum(notes[k % 4], 0.8 * take.beat), k + 0.02)
    result = transcribe(take.done(), SR)
    line = sorted((h for h in result.hits if h.tone), key=lambda h: h.time)
    assert len(line) == 8
    midi = [12 * np.log2(h.pitch_hz / 440.0) + 69 for h in line]
    assert midi == pytest.approx([45, 48, 50, 52] * 2, abs=0.5)
    assert [h.beat for h in line] == pytest.approx(range(8), abs=0.08)
    assert all(0.35 < h.length / take.beat < 0.95 for h in line)
    bass = [s for s in result.sounds if s.category in ("bass", "tone")]
    assert len(bass) == 1 and bass[0].pitched
    assert sorted(s.category for s in result.sounds if s not in bass) == ["kick", "snare"]


# --------------------------------------------------------------------------
# Fills and swing, held to a higher standard
# --------------------------------------------------------------------------
def fill_take(per: int, jitter: float, seed: int = 4) -> np.ndarray:
    """Two bars of rock with a last-beat fill of ``per`` hits, a little loose."""
    take = Take(100.0, 2, seed=seed)
    wobble = np.random.default_rng(seed)
    for k in range(8):
        last = k == 7
        if k % 2 == 0:
            take.put(kick(take.rng), k)
        elif not last:
            take.put(snare(take.rng), k)
        if last:
            for i in range(per):
                take.put(snare(take.rng, 0.8), k + i / per + wobble.normal(0, jitter))
        else:
            take.put(hat(take.rng, 0.7), k + 0.5 + wobble.normal(0, jitter))
    return take.done()


@pytest.mark.parametrize("per", [3, 6, 8])
def test_each_kind_of_fill_gets_its_own_grid(per):
    assert transcribe(fill_take(per, 0.0), SR).timing.beat_grids == {7: per}


@pytest.mark.parametrize("per", [6, 8])
def test_a_loose_fast_fill_is_still_told_apart_from_its_neighbour(per):
    """Sixteenth triplets and 32nds are close; the finer grid must not win by
    having more lines to catch a wobble."""
    assert transcribe(fill_take(per, 0.012), SR).timing.beat_grids == {7: per}


def test_a_tempo_drifting_off_the_grid_is_not_called_swing():
    from acapella.dsp.beatbox_transcribe import measure_swing

    beats = np.concatenate([k + np.array([0.0, 0.25, 0.5, 0.75]) for k in range(16)])
    drifting = beats + np.where(np.arange(beats.size) < 32, 0.0, 0.06) * (np.arange(beats.size) % 2)
    assert measure_swing(drifting, {}) == 0.0


def test_sixteenth_swing_is_measured():
    from acapella.dsp.beatbox_transcribe import measure_swing

    beats = np.concatenate([k + np.array([0.0, 0.25 + 0.075, 0.5, 0.75 + 0.075]) for k in range(8)])
    assert measure_swing(beats, {}) == pytest.approx(0.3, abs=0.01)


def test_a_take_at_another_tempo_is_not_forced_onto_the_songs_grid():
    """Performed at 100 against a song at 120: the singer's own beat is used,
    even where the song's grid would have fitted nearly as well."""
    result = transcribe(rock(bars=1, fill=False), SR, song_beats=lambda t: np.asarray(t) * 2.0)
    assert not result.timing.from_song
    assert result.timing.bpm == pytest.approx(100.0, abs=1.0)


def test_a_snare_with_a_strong_low_body_is_still_named_a_snare():
    """Found in real use: a "pf" snare whose chest body put a third of its energy
    down low was named "Kick 2". Its bright noisy burst makes it a snare."""
    rng = np.random.default_rng(7)
    beat = 60.0 / 100.0
    take = np.zeros(int(8 * beat * SR) + SR)
    for i in range(8):
        hit = kick(rng) if i % 2 == 0 else snare(rng)
        if i % 2:
            t = np.arange(hit.size) / SR
            hit = hit + 0.9 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.03)
        at = int((0.5 + i * beat) * SR)
        take[at:at + hit.size] += hit
    for i in range(16):
        h = hat(rng)
        at = int((0.5 + i * beat / 2) * SR)
        take[at:at + h.size] += h
    names = sorted(s.name for s in transcribe(take, SR, hum_line=False).sounds)
    assert names == ["Hi-hat", "Kick", "Snare"]
