"""The built-in sampler / slicer: modes, slices, ADSR, choke, and Send to sampler."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.core.model import SamplerSettings, SamplerSlice  # noqa: E402
from acapella.dsp import sampler  # noqa: E402
from acapella.dsp.synth import SynthNote  # noqa: E402
from tests.test_clip_edit import SR, add_audio, make  # noqa: E402


def _tone(freq=220.0, seconds=1.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _pitch(audio, sr=SR):
    seg = audio[: min(audio.size, 16384)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=1 << 18))
    return np.argmax(spec) * sr / (1 << 18)


def _chops(sr=SR):
    """Four distinct 'syllables' (tones) with gaps: easy onsets."""
    parts = []
    for f in (200, 300, 450, 600):
        n = int(0.25 * sr)
        k = np.arange(n)
        parts.append((0.5 * np.sin(2 * np.pi * f * k / sr) * np.exp(-k / (0.08 * sr))).astype(np.float32))
        parts.append(np.zeros(int(0.15 * sr), dtype=np.float32))
    return np.concatenate([np.zeros(int(0.05 * sr), np.float32)] + parts)


def test_classic_repitches_chromatically_and_holds_with_adsr():
    settings = SamplerSettings(mode="classic", root=60, attack=0.01, release=0.05, fade_in=0, fade_out=0)
    km = sampler.build_keymap(settings, _tone(220.0, 2.0), SR)
    out = sampler.render(km, [SynthNote(0, int(0.5 * SR), 72, 127)], SR, SR)
    assert _pitch(out[: int(0.4 * SR)]) == pytest.approx(440.0, rel=0.01)       # an octave up
    # Held 0.5 s, then a 50 ms release: silent after that.
    assert np.max(np.abs(out[int(0.56 * SR):])) < 1e-6
    assert np.max(np.abs(out[int(0.2 * SR):int(0.4 * SR)])) == pytest.approx(0.5, rel=0.02)


def test_classic_with_pitch_kept_keeps_the_length():
    settings = SamplerSettings(mode="classic", root=60, pitch_mode="preserve", attack=0.001, fade_out=0)
    km = sampler.build_keymap(settings, _tone(220.0, 1.0), SR)
    held = SR * 2
    out = sampler.render(km, [SynthNote(0, held, 67, 127)], held, SR)   # a fifth up
    assert _pitch(out[2000:20000]) == pytest.approx(220.0 * 2 ** (7 / 12), rel=0.02)
    sounding = np.nonzero(np.abs(out) > 0.01)[0]
    assert sounding[-1] / SR == pytest.approx(1.0, abs=0.03)           # still a second long


def test_one_shot_fires_the_whole_sound_and_ignores_note_off():
    settings = SamplerSettings(mode="oneshot", fade_in=0, fade_out=0, attack=0.0)
    sound = _tone(330.0, 0.8)
    km = sampler.build_keymap(settings, sound, SR)
    out = sampler.render(km, [SynthNote(100, 110, 40, 127)], SR, SR)
    assert np.count_nonzero(np.abs(out) > 1e-4) == pytest.approx(0.8 * SR, rel=0.01)
    assert _pitch(out[200:]) == pytest.approx(330.0, rel=0.01)


def test_slices_map_to_pads_with_reverse_gain_and_choke():
    audio = _chops()
    spans = sampler.slices_on_onsets(audio, SR)
    assert len(spans) == 4
    settings = SamplerSettings(mode="slice", slices=[SamplerSlice(a, b) for a, b in spans], attack=0.0)
    settings.slices[1].gain_db = -6.0
    settings.slices[2].reverse = True
    km = sampler.build_keymap(settings, audio, SR)
    assert [z.lo for z in km.zones] == [36, 37, 38, 39]
    one = sampler.render(km, [SynthNote(0, 10, 36, 127)], SR, SR)
    two = sampler.render(km, [SynthNote(0, 10, 37, 127)], SR, SR)
    assert _pitch(one) == pytest.approx(200.0, rel=0.02)
    assert _pitch(two) == pytest.approx(300.0, rel=0.02)
    # -6 dB: half the peak of the same slice at 0 dB.
    settings.slices[1].gain_db = 0.0
    flat = sampler.render(sampler.build_keymap(settings, audio, SR), [SynthNote(0, 10, 37, 127)], SR, SR)
    assert np.max(np.abs(two)) == pytest.approx(0.5 * np.max(np.abs(flat)), rel=0.02)
    # Reversed: the decay runs backwards, loudest at the end.
    rev = sampler.render(km, [SynthNote(0, 10, 38, 127)], SR, SR)
    sounding = np.abs(rev[: int(spans[2][1] * SR - spans[2][0] * SR)])
    assert np.argmax(sounding) > 0.6 * sounding.size
    # Choke: slices 1 and 2 in group 1 -- the second cuts the first within 5 ms.
    settings.slices[0].choke = settings.slices[1].choke = 1
    km = sampler.build_keymap(settings, audio, SR)
    cut_at = int(0.1 * SR)
    both = sampler.render(km, [SynthNote(0, 10, 36, 127), SynthNote(cut_at, cut_at + 10, 37, 127)], SR, SR)
    alone = sampler.render(km, [SynthNote(cut_at, cut_at + 10, 37, 127)], SR, SR)
    after = slice(cut_at + int(0.006 * SR), cut_at + int(0.2 * SR))
    np.testing.assert_allclose(both[after], alone[after], atol=1e-6)


def test_velocity_scales_and_grid_slicing():
    settings = SamplerSettings(mode="oneshot", attack=0.0, fade_in=0, fade_out=0)
    km = sampler.build_keymap(settings, _tone(), SR)
    loud = sampler.render(km, [SynthNote(0, 1, 60, 127)], SR // 2, SR)
    soft = sampler.render(km, [SynthNote(0, 1, 60, 64)], SR // 2, SR)
    assert np.max(np.abs(soft)) == pytest.approx(np.max(np.abs(loud)) * 64 / 127, rel=1e-3)
    grid = sampler.slices_on_grid(2.0, 120.0, 0.5)              # eighths at 120: 0.25 s
    assert len(grid) == 8 and grid[1] == pytest.approx((0.25, 0.5))


def test_send_to_sampler_makes_a_playing_track(tmp_path):
    studio = make(tmp_path)
    audio = _chops()
    _take, clip = add_audio(studio, audio, track_index=0, start_beat=4.0)
    track = studio.send_to_sampler(clip.id, mode="slice")
    assert track is not None and studio.is_sampler(track.id)
    pads = studio.sampler_pads(track.id)
    assert [p["note"] for p in pads] == [36, 37, 38, 39]
    part = studio.project.part_for_track(track)
    assert sorted(n.pitch for n in part.notes) == [36, 37, 38, 39]
    # The chops play back where they were sung.
    out = studio.renderer._track_dry(studio.project.track_by_id(track.id), 0, studio.renderer.full_length())
    at = int(studio.project.score.tempo_map.beat_to_time(4.0) * SR)
    ref = studio.renderer.clip_audio(clip)
    n = min(ref.size, out.size - at)
    assert np.corrcoef(out[at:at + n], ref[:n])[0, 1] > 0.98
    # Re-slicing on the grid, editing a slice, switching mode -- each one undo step.
    assert studio.reslice(track.id, "grid", 1.0) >= 2
    assert studio.set_slice(track.id, 0, reverse=True, choke=2)
    assert studio.set_sampler(track.id, mode="classic", pitch_mode="repitch")
    assert studio.project.track_by_id(track.id).instrument.sampler.mode == "classic"
    studio.undo()
    assert studio.project.track_by_id(track.id).instrument.sampler.mode == "slice"
    studio.shutdown()
