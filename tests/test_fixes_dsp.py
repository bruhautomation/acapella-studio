"""Regressions for the analysis / PSOLA / quantize / beatbox / MIDI fixes.

Nine defects, F91-F99 of the nine-way review. Every one of them was quiet --
the audio came back at a plausible level with the wrong thing in it, or the
right thing stored against a name nothing looked up -- so each test here
measures the specific thing that was wrong rather than that something happened:

* F91  a note sung twice on one pitch came back as one note, because the onset
       filter read the level envelope 23 ms late
* F92  grid quantize snapped to a grid phase-locked to the clip, not the song
* F93  tightening one beatbox hit ramped down the attack of the next one
* F94  sliding the first note of a clip stretched it instead of moving it
* F95  a de-ess was orphaned by trimming the clip across the "s"
* F96  a trimmed beatbox clip reported a hit at its first sample
* F97  detect_hits cast the whole take once per hit
* F98  MIDI import was quadratic in note count
* F99  analyze() raised a numpy broadcast error on a take under 25 ms
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import (  # noqa: E402
    CorrectionSettings, NoteEdit, QuantizeMode, QuantizeSettings,
)
from acapella.core.timebase import TempoEvent, TempoMap  # noqa: E402
from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp import beatbox as bb  # noqa: E402
from acapella.dsp import quantize as qz  # noqa: E402
from acapella.dsp import tighten as tg  # noqa: E402
from acapella.dsp.analysis import ClipAnalysis, DetectedNote, midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for, sibilant_key_for  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from acapella.midi import importer as imp  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


# ==========================================================================
# F91 -- the onset filter read the level envelope half a frame late
# ==========================================================================
def crisp(midi: float, seconds: float, attack_ms: float = 8.0) -> np.ndarray:
    """A note that starts like a consonant instead of swelling in.

    ``voice_like`` ramps in over 25 ms (``min(t, seconds - t) * 40``), and that
    is exactly what hid this bug: a level window read 23 ms late still caught
    the swell, so test_segmentation's re-attack test passed with the fault in
    place. A sung "la" reaches full level in about 8 ms, and then the dip the
    onset filter is looking for has already gone by the time it looks.
    """
    y = voice_like(float(midi_to_hz(midi)), seconds, sr=SR).astype(np.float64)
    t = np.arange(y.size) / SR
    swell = np.minimum(1.0, np.minimum(t, seconds - t) * 40.0)
    wanted = np.minimum(1.0, np.minimum(t, seconds - t) * (1000.0 / attack_ms))
    return (y / np.maximum(swell, 1e-6) * wanted).astype(np.float32)


LA_NOTE, LA_GAP = 0.25, 0.02


def la_la_la(count: int = 5, midi: float = 57.0) -> np.ndarray:
    """``count`` short notes on ONE pitch, with gaps too brief to read as rests.

    pYIN's 46 ms frame reads straight across a 20 ms gap, so voicing never
    drops and the pitch never changes: the onset is the only thing that can cut
    these apart.
    """
    gap = np.zeros(int(LA_GAP * SR), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for _ in range(count):
        pieces.extend([crisp(midi, LA_NOTE), gap])
    return np.concatenate(pieces[:-1])


def test_the_level_envelope_and_the_onset_filter_share_one_framing():
    """Frame i covers [i*HOP, i*HOP+FRAME), so it is centred half a frame late.

    ``level_envelope`` always accounted for that and ``_articulated`` did not,
    which is the whole of F91. They read it through one helper now.
    """
    y = la_la_la()
    small, small_sr = an._resample(np.asarray(y, dtype=np.float32), SR, an.ANALYSIS_SR)
    rms, frame_times = an._rms_frames(small, small_sr)
    assert rms.size == frame_times.size
    assert frame_times[0] == pytest.approx(an.FRAME / 2.0 / small_sr)
    assert frame_times[0] == pytest.approx(0.0232, abs=0.0005), "512 samples at 22050"
    step = an.HOP / float(small_sr)
    assert np.allclose(np.diff(frame_times), step)


def test_five_las_on_one_pitch_are_five_onsets_not_none():
    """Measured before the fix: detect_onsets returned an EMPTY array."""
    onsets = an.detect_onsets(la_la_la(), SR)
    boundaries = [i * (LA_NOTE + LA_GAP) for i in range(1, 5)]
    assert onsets.size == 4, f"kept {onsets.size} of 4 re-articulations: {onsets}"
    for want in boundaries:
        assert any(abs(float(t) - want) < 0.06 for t in onsets), (
            f"nothing within 60 ms of the gap at {want:.3f}: {np.round(onsets, 3)}"
        )


def test_five_las_on_one_pitch_segment_into_five_notes():
    """Before the fix this was one 1.33 s note: one blob for five sung notes."""
    notes = an.analyze(la_la_la(), SR).notes
    assert len(notes) == 5, (
        f"five notes came back as {len(notes)}: "
        f"{[(round(n.start, 3), round(n.end, 3)) for n in notes]}"
    )
    for note in notes:
        assert 0.15 < note.duration < 0.40, f"note {note} is not one of the las"
        assert note.midi == pytest.approx(57.0, abs=0.4)


def test_a_held_note_is_still_one_note_with_the_shifted_window():
    """The window moved, so the vibrato guard has to be checked again."""
    wobble = 2.0 ** (0.9 / 12.0) - 1.0        # voice_like wants a fraction
    held = voice_like(float(midi_to_hz(62)), 1.3, sr=SR, vibrato=wobble)
    assert an.detect_onsets(held, SR).size <= 1
    assert len(an.analyze(held, SR).notes) == 1


# ==========================================================================
# F92 -- the sung grid is the song's grid
# ==========================================================================
def tempo_map(bpm: float = 120.0, origin: float = 0.0) -> TempoMap:
    tm = TempoMap(events=[TempoEvent(0.0, bpm)])
    tm.bar_origin_beat = origin
    return tm


def lines_in_song_beats(tm: TempoMap, clip_start_beat: float, duration: float,
                        division: int, swing: float = 0.0) -> list[float]:
    lines = qz.grid_times(tm, clip_start_beat, duration, division, swing)
    origin_time = tm.beat_to_time(clip_start_beat)
    return [tm.time_to_beat(origin_time + float(t)) for t in lines]


@pytest.mark.parametrize("clip_start_beat", [0.0, 4.0, 4.25, 2.37, 1.0 / 3.0])
def test_grid_lines_sit_on_the_songs_own_division(clip_start_beat):
    """Every split leaves an off-grid clip, so this is the ordinary case.

    Before the fix a clip starting at beat 4.25 had its "grid" at
    4.25/4.75/5.25 -- lines the ruler never draws.
    """
    tm = tempo_map()
    beats = lines_in_song_beats(tm, clip_start_beat, 2.0, 8)
    assert beats, "the clip is two seconds long; there are lines in it"
    for beat in beats:
        assert beat / 0.5 == pytest.approx(round(beat / 0.5), abs=1e-6), (
            f"line at song beat {beat} is not an eighth of the song's grid"
        )
    assert min(beats) >= clip_start_beat - 1e-9


def test_a_sixteenth_pickup_moves_the_sung_grid_with_the_ruler():
    """`bar_origin_beat` is set by the importer from the first note's phase."""
    tm = tempo_map(origin=0.25)
    beats = lines_in_song_beats(tm, 0.0, 2.0, 8)
    assert beats[0] == pytest.approx(0.25), beats
    for beat in beats:
        assert (beat - 0.25) / 0.5 == pytest.approx(round((beat - 0.25) / 0.5), abs=1e-6)


def test_swing_swings_the_songs_offbeats_whatever_the_clip_starts_on():
    """beatbox.py promises "16ths, swing 0.2 is one thing everywhere"."""
    tm = tempo_map()
    grid = bb.Grid(division=8, swing=0.4)
    wanted = {round(grid.line(k), 9) for k in range(-4, 40)}
    for clip_start_beat in (0.0, 0.5, 1.75, 4.25):
        beats = lines_in_song_beats(tm, clip_start_beat, 2.0, 8, swing=0.4)
        assert beats
        for beat in beats:
            assert round(beat, 9) in wanted, (
                f"clip at {clip_start_beat}: line at {beat} is not a swung "
                f"line of the song's grid"
            )


def test_a_clip_on_a_grid_line_is_unchanged():
    """The behaviour that was already right must not move."""
    tm = tempo_map()
    for clip_start_beat in (0.0, 2.0, 4.0):
        lines = qz.grid_times(tm, clip_start_beat, 1.0, 8)
        assert np.allclose(lines, [0.0, 0.25, 0.5, 0.75, 1.0]), lines


def synthetic_clip(notes: list[tuple[float, float, float]], duration: float,
                   origin: float = 0.0) -> ClipAnalysis:
    """A ClipAnalysis carrying nothing but the notes, for time-map tests."""
    empty = an.empty_analysis(SR)
    return ClipAnalysis(
        sample_rate=SR, duration=duration, f0=empty.f0,
        notes=[DetectedNote(s, e, m) for s, e, m in notes], origin=origin,
    )


def test_grid_quantize_leaves_an_already_on_grid_note_alone():
    """A clip starting at beat 4.25 with four notes dead on the song's eighths.

    Measured before the fix: each one was dragged 0.25 beats (125 ms) EARLY,
    off the grid it was already on.
    """
    tm = tempo_map()
    clip_start_beat = 4.25
    origin_time = tm.beat_to_time(clip_start_beat)
    sung = [4.5, 5.0, 5.5, 6.0]
    starts = [tm.beat_to_time(b) - origin_time for b in sung]
    clip = synthetic_clip([(s, s + 0.2, 60.0) for s in starts], 1.2)
    settings = QuantizeSettings(
        enabled=True, mode=QuantizeMode.GRID, grid_division=8, strength=1.0,
        window_ms=200.0, max_shift_ms=200.0,
    )
    tmap = qz.build_time_map(clip, settings, tempo_map=tm,
                             clip_start_beat=clip_start_beat)
    for start in starts:
        moved = float(tmap.to_output(start)) - start
        assert abs(moved) < 0.005, f"a note on the grid moved {moved * 1000:.0f} ms"


def test_grid_quantize_still_pulls_an_off_grid_note_onto_the_line():
    """...so the test above is not passing merely because nothing happens."""
    tm = tempo_map()
    clip_start_beat = 4.25
    origin_time = tm.beat_to_time(clip_start_beat)
    late = tm.beat_to_time(5.0 + 0.12) - origin_time      # 60 ms late at 120 bpm
    on_line = tm.beat_to_time(5.0) - origin_time
    clip = synthetic_clip([(late, late + 0.2, 60.0)], 1.2)
    settings = QuantizeSettings(
        enabled=True, mode=QuantizeMode.GRID, grid_division=8, strength=1.0,
        window_ms=200.0, max_shift_ms=200.0,
    )
    tmap = qz.build_time_map(clip, settings, tempo_map=tm,
                             clip_start_beat=clip_start_beat)
    landed = float(tmap.to_output(late))
    assert abs(landed - on_line) < 0.01, (
        f"a note 60 ms late landed at {landed:.3f}, wanted {on_line:.3f}"
    )


# ==========================================================================
# F93 -- tightening one hit must not touch any other hit
# ==========================================================================
def beat_take(hits=(0.10, 0.35, 0.60, 0.85), total=1.30, sr=SR) -> np.ndarray:
    """A groove whose hits are closer together than TAIL_SECONDS.

    That is what makes the slices contiguous, and a feather running past the
    end of one slice land on the next hit's attack. Room noise throughout,
    because a take with digital silence between the hits cannot show whether a
    feather reached room tone that was there to be faded.
    """
    y = (np.random.default_rng(7).standard_normal(int(total * sr)) * 0.002)
    y = y.astype(np.float32)
    n = int(0.20 * sr)
    t = np.arange(n) / sr
    body = np.sin(2 * np.pi * 110.0 * t) * np.exp(-t / 0.05)
    ramp = max(1, int(0.0015 * sr))
    body[:ramp] *= np.linspace(0.0, 1.0, ramp)
    for at in hits:
        i = int(at * sr)
        y[i:i + n] += body[:y.size - i].astype(np.float32)
    return y


def test_tightening_one_hit_leaves_every_other_hit_bit_identical():
    """Measured before the fix: hit 1's attack peak fell 5.57 dB, untouched."""
    hits = (0.10, 0.35, 0.60, 0.85)
    audio = beat_take(hits)
    spans = tg.slices(hits, audio.size / SR)
    assert spans[0][1] == pytest.approx(hits[1], abs=1e-9), "slices are contiguous"

    moves = [tg.Move(start=lo, end=hi, target=lo) for lo, hi in spans]
    moves[0] = tg.Move(start=spans[0][0], end=spans[0][1],
                       target=spans[0][0], gain=0.5)
    out = tg.apply(audio, SR, moves)

    for index in (1, 2, 3):
        lo, hi = (int(round(x * SR)) for x in spans[index])
        assert np.array_equal(out[lo:hi], audio[lo:hi]), (
            f"hit {index} was changed although nothing was asked of it"
        )
    edited_lo, edited_hi = (int(round(x * SR)) for x in spans[0])
    assert not np.array_equal(out[edited_lo:edited_hi], audio[edited_lo:edited_hi]), (
        "the edit did not reach the hit it was aimed at"
    )


def test_only_the_edited_hits_own_slice_changes():
    hits = (0.10, 0.35, 0.60, 0.85)
    audio = beat_take(hits)
    spans = tg.slices(hits, audio.size / SR)
    moves = [tg.Move(start=lo, end=hi, target=lo) for lo, hi in spans]
    moves[1] = tg.Move(start=spans[1][0], end=spans[1][1],
                       target=spans[1][0], mute=True)
    out = tg.apply(audio, SR, moves)

    differing = np.nonzero(out[:audio.size] != audio)[0]
    assert differing.size, "muting a hit has to change something"
    lo, hi = (int(round(x * SR)) for x in spans[1])
    assert int(differing.min()) >= lo
    assert int(differing.max()) < hi, (
        f"changes ran {differing.max() / SR:.4f}s past the slice end "
        f"{spans[1][1]:.4f}s -- the feather is on the next hit"
    )


def test_a_feather_still_lands_where_there_is_room():
    """Room tone either side of a lone hit must still be faded, not clicked."""
    audio = beat_take(hits=(0.50,), total=1.5)
    span = tg.slices((0.50,), audio.size / SR)[0]
    move = tg.Move(start=span[0], end=span[1], target=span[0], mute=True)
    out = tg.apply(audio, SR, [move])
    edge = max(1, int(tg.EDGE_SECONDS * SR))
    lo = int(round(span[0] * SR))
    before = audio[lo - edge:lo]
    faded = out[lo - edge:lo]
    assert np.any(np.abs(before) > 1e-9), "there is room tone to fade"
    assert faded[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.abs(faded) <= np.abs(before) + 1e-9)


# ==========================================================================
# F94 -- sliding the first note of a clip moves it, it does not stretch it
# ==========================================================================
SLIDE = 0.120
#: A slide small enough to hear nothing and large enough to keep the render on
#: the PSOLA path, so a baseline is like for like. A clip with no edits at all
#: skips resynthesis entirely and is not comparable.
INAUDIBLE = 0.0005


@pytest.mark.parametrize("first_start", [0.0, -0.2905, 0.05])
def test_a_hand_slide_of_the_first_note_translates_it(first_start):
    """Start and end have to move together, whatever the note's own start is.

    ``0.0``     the first note of an untrimmed clip;
    ``-0.2905`` a clip trimmed into the note -- slice_analysis deliberately
                keeps it at its true start, which used to be dropped too;
    ``0.05``    just inside the clip, where MAX_LOCAL_RATIO used to eat 73% of
                the move without saying so.
    """
    note = DetectedNote(first_start, first_start + 0.6, 72.0)
    clip = synthetic_clip(
        [(note.start, note.end, note.midi), (0.7, 1.3, 74.0), (1.4, 2.0, 76.0)],
        2.2,
    )
    edits = {note_key_for(clip, note): NoteEdit(time=SLIDE)}
    tmap = qz.build_time_map(clip, QuantizeSettings(enabled=False), edits=edits)

    start_moved = float(tmap.to_output(note.start)) - note.start
    end_moved = float(tmap.to_output(note.end)) - note.end
    assert start_moved == pytest.approx(SLIDE, abs=0.01), (
        f"asked for +{SLIDE * 1000:.0f} ms, the note's start moved "
        f"{start_moved * 1000:+.0f} ms"
    )
    assert end_moved == pytest.approx(SLIDE, abs=0.01)
    assert abs(end_moved - start_moved) < 0.01, "it stretched instead of moving"


def three_notes() -> np.ndarray:
    """Three sung notes, the first one starting on the clip's first sample."""
    return np.concatenate([
        voice_like(float(midi_to_hz(m)), 0.6, sr=SR) for m in (72, 74, 76)
    ])


def envelope(audio: np.ndarray, sr: int = SR, window: float = 0.005) -> np.ndarray:
    n = max(1, int(window * sr))
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    padded = np.pad(np.square(np.asarray(mono, dtype=float)), (0, n))
    running = np.concatenate([[0.0], np.cumsum(padded)])
    return np.sqrt((running[n:] - running[:-n]) / n)


def first_note_span(audio: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """(when the first note arrives, how long it lasts) from the envelope."""
    env = envelope(audio, sr)
    threshold = float(np.max(env)) * 0.25
    above = np.nonzero(env > threshold)[0]
    assert above.size, "no note in this render at all"
    start = int(above[0])
    below = np.nonzero(env[start:] <= threshold)[0]
    end = start + int(below[0]) if below.size else env.size
    return start / sr, (end - start) / sr


def slid_clip(tmp_path, offset: float, trim: float = 0.0):
    """Render a clip with its first note slid by ``offset``.

    ``trim`` moves the clip's left edge into that note, which is the case
    `slice_analysis` keeps at a negative clip-local start -- and the case where
    the clip's very first sample is mid-note at full level.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    studio = make(tmp_path)
    _take, clip = add_audio(studio, three_notes())
    clip.correction = CorrectionSettings(enabled=False)
    clip.source_start = trim
    renderer = Renderer(studio.session)
    analysis = renderer.analyse(clip)
    note = analysis.notes[0]
    wanted = -trim if trim else 0.0
    assert note.start == pytest.approx(wanted, abs=0.05), (
        f"the fixture's first note should start at {wanted}, not {note.start}"
    )
    clip.note_edit(note_key_for(analysis, note)).time = offset
    return Renderer(studio.session).clip_audio(clip)


def test_the_first_note_arrives_later_and_is_not_longer(tmp_path):
    """The symptom Ben reported: "it doesn't go where you think it will".

    Measured before the fix, through Renderer.clip_audio: the note's start did
    not move at all and its length grew by 110 ms, while the untouched second
    note slid 116 ms later.
    """
    base_start, base_width = first_note_span(slid_clip(tmp_path / "a", INAUDIBLE))
    slid_start, slid_width = first_note_span(slid_clip(tmp_path / "b", SLIDE))

    assert slid_start - base_start == pytest.approx(SLIDE, abs=0.035), (
        f"the note arrived {(slid_start - base_start) * 1000:+.0f} ms later, "
        f"asked for {SLIDE * 1000:.0f} ms"
    )
    assert slid_width - base_width == pytest.approx(0.0, abs=0.035), (
        f"the note grew by {(slid_width - base_width) * 1000:+.0f} ms: "
        f"it was stretched, not moved"
    )


def test_the_gap_the_slide_opens_is_quiet(tmp_path):
    """Nothing was sung before the first note, so nothing may be invented.

    PSOLA clamped an out-of-range input time to sample 0 and laid that one grain
    down over and over. The clip here is trimmed 0.3 s into its first note, so
    the clip's own first sample is mid-note at full level: the invented pre-roll
    was a full-level tone at the note's own pitch, which is to say the note
    appeared not to have moved at all -- start +0.000 s, length +0.116 s.
    """
    audio = slid_clip(tmp_path / "c", SLIDE, trim=0.3)
    env = envelope(audio)
    gap = env[:int((SLIDE - 0.015) * SR)]
    body = env[int((SLIDE + 0.05) * SR):int(0.25 * SR)]
    assert body.size and gap.size
    quietness = 20.0 * np.log10(max(float(gap.max()), 1e-12)
                                / max(float(body.mean()), 1e-12))
    assert quietness < -20.0, (
        f"the gap the slide opened peaks only {quietness:.1f} dB below the note"
    )


def test_a_trimmed_clips_first_note_moves_too(tmp_path):
    """The comp-seam case, end to end. Measured before the fix: start +0.000 s,
    length +0.110 s, and the untouched next note +0.134 s."""
    base_start, base_width = first_note_span(slid_clip(tmp_path / "d", INAUDIBLE,
                                                       trim=0.3))
    slid_start, slid_width = first_note_span(slid_clip(tmp_path / "e", SLIDE,
                                                       trim=0.3))
    assert slid_start - base_start == pytest.approx(SLIDE, abs=0.035), (
        f"the note arrived {(slid_start - base_start) * 1000:+.0f} ms later"
    )
    assert slid_width - base_width == pytest.approx(0.0, abs=0.035), (
        f"the note grew by {(slid_width - base_width) * 1000:+.0f} ms"
    )


# ==========================================================================
# F95 -- a de-ess survives trimming the clip across the "s"
# ==========================================================================
def test_a_sibilant_keeps_its_take_time_identity_when_the_clip_is_trimmed(tmp_path):
    from tests.test_deess import harsh, loudest_span

    studio, clip, analysis = harsh(tmp_path, ess_gain=0.9)
    span = loudest_span(analysis)
    key = sibilant_key_for(analysis, span[0])
    assert studio.de_ess(clip.id, strength=1.0) == 1
    assert key in clip.note_edits

    clip.source_start = span[0] + 0.04          # trim 40 ms into the "s"
    studio.renderer.invalidate()
    trimmed = Renderer(studio.session).analyse(clip)
    moved = loudest_span(trimmed)
    assert moved[0] < 0.0, "the s now straddles the clip's left edge"
    assert sibilant_key_for(trimmed, moved[0]) == key, (
        "trimming renamed the s, so the stored de-ess matches nothing"
    )


def test_a_de_ess_still_applies_after_the_clip_is_trimmed_across_it(tmp_path):
    """The failure the de-esser is most prone to: stored perfectly, does nothing.

    Measured before the fix: after the trim the de-essed render was
    bit-identical to the un-de-essed one.
    """
    from tests.test_deess import harsh, loudest_span

    studio, clip, analysis = harsh(tmp_path, ess_gain=0.9)
    span = loudest_span(analysis)
    assert studio.de_ess(clip.id, strength=1.0) == 1
    stored = dict(clip.note_edits)

    clip.source_start = span[0] + 0.04
    studio.renderer.invalidate()

    def loudness_of_the_remaining_s() -> float:
        trimmed = Renderer(studio.session).analyse(clip)
        moved = loudest_span(trimmed)
        audio = Renderer(studio.session).clip_audio(clip)
        lo = int(max(0.0, moved[0] + 0.005) * SR)
        hi = int(min(moved[1] - 0.005, moved[0] + 0.15) * SR)
        assert hi > lo
        return float(np.sqrt(np.mean(np.square(audio[lo:hi]))))

    with_edit = loudness_of_the_remaining_s()
    clip.note_edits.clear()
    studio.renderer.invalidate()
    without = loudness_of_the_remaining_s()

    assert stored, "the de-ess was stored"
    assert with_edit < without * 0.9, (
        f"the remaining s renders at {with_edit:.5f} de-essed and {without:.5f} "
        f"without -- the edit was orphaned by the trim"
    )


# ==========================================================================
# F96 -- a trimmed beatbox clip must not report a hit at its first sample
# ==========================================================================
def ring_out(trim: float, sr: int = SR) -> np.ndarray:
    """A groove, cut part way through a hit's decay -- what a left trim gives."""
    y = np.zeros(int(2.2 * sr), dtype=np.float32)
    n = int(0.4 * sr)
    t = np.arange(n) / sr
    body = np.sin(2 * np.pi * 90.0 * t) * np.exp(-t / 0.12)
    ramp = max(1, int(0.0015 * sr))
    body[:ramp] *= np.linspace(0.0, 1.0, ramp)
    for at in (0.0, 0.5, 1.0, 1.5):
        i = int(at * sr)
        y[i:i + n] += body[:y.size - i].astype(np.float32)
    y += (np.random.default_rng(3).standard_normal(y.size) * 0.0008).astype(np.float32)
    return y[int(trim * sr):]


@pytest.mark.parametrize("trim", [0.05, 0.08, 0.12, 0.20, 0.30])
def test_a_caller_that_knows_the_buffer_is_trimmed_gets_no_phantom_hit(trim):
    """`at_take_start=False` means "this is a slice, not the start of a take".

    There is then nothing in front of frame 0 to invent a rise out of. Measured
    before the fix, every one of these trims reported a hit at the first sample.
    """
    buf = ring_out(trim)
    onsets = bb.find_onsets(buf, SR, at_take_start=False)
    assert onsets.size, "the real hits after the trim are still there"
    assert float(onsets.min()) > 0.01, (
        f"a hit nobody played at clip second {onsets.min():.4f}"
    )
    assert bb.detect_hits(buf, SR, at_take_start=False)[0].time > 0.01


def test_a_hit_on_the_very_first_sample_is_still_found():
    """The documented case the opening-window rule exists for, unchanged."""
    from tests.test_beatbox import SR as KIT_SR
    from tests.test_beatbox import mouth_kick

    kick = mouth_kick(np.random.default_rng(1))
    for lead_ms in (0, 1, 5):
        audio = np.zeros(KIT_SR, dtype=np.float32)
        at = int(lead_ms / 1000.0 * KIT_SR)
        audio[at:at + kick.size] += (
            kick / np.max(np.abs(kick)) * 0.7
        ).astype(np.float32)
        hits = bb.detect_hits(audio, KIT_SR)
        assert hits and hits[0].lane == "kick", f"missed a kick {lead_ms} ms in"
        assert abs(hits[0].time - lead_ms / 1000.0) < 0.003


@pytest.mark.parametrize("lane", ["kick", "snare", "hat", "open_hat"])
def test_a_real_attack_at_the_buffers_start_reads_as_a_rise(lane):
    """What keeps the test above passing: a mouth attack builds in ~1.5 ms.

    Measured over 800 synthetic mouth sounds placed 0-5 ms in, the least
    convincing (a snare) read 9.6 dB below the loudest block of its opening, so
    OPENING_RISE_DB sits 3.6 dB clear of the worst of them.
    """
    from tests.test_beatbox import MOUTHS
    from tests.test_beatbox import SR as KIT_SR

    for seed in range(8):
        sound = MOUTHS[lane](np.random.default_rng(seed))
        sound = (sound / np.max(np.abs(sound)) * 0.7).astype(np.float64)
        for lead_ms in (0, 1, 5):
            audio = np.zeros(KIT_SR)
            at = int(lead_ms / 1000.0 * KIT_SR)
            audio[at:at + sound.size] += sound[:audio.size - at]
            audio += np.random.default_rng(seed + 500).standard_normal(audio.size) * 0.002
            assert bb._opens_on_a_rise(audio, KIT_SR), (
                f"a real {lane} {lead_ms} ms in did not read as an attack"
            )


def test_most_ring_outs_do_not_read_as_an_opening_attack(monkeypatch):
    """How far the buffer alone can get, stated as the number it is.

    A hit at sample 0 and a clip trimmed into a ring-out are the same signal;
    only the caller knows which it has (see the ``at_take_start`` test above).
    What the buffer can say is whether it opens on a *rise*, judged at 0.5 ms
    resolution -- and a ring-out cut within half a millisecond of a zero
    crossing of a low thump opens on one too. Measured over 1262 cuts of four
    grooves that all produced a phantom before the fix, 79% are rejected; this
    guards that rate rather than pretending it is 100%.
    """
    from tests.test_beatbox import SR as KIT_SR
    from tests.test_beatbox import perform

    real_test = bb._opens_on_a_rise

    def phantom_at_zero(buf, judge) -> bool:
        monkeypatch.setattr(bb, "_opens_on_a_rise", judge)
        found = bb.find_onsets(buf, KIT_SR)
        return bool(found.size and found[0] < 0.004)

    still_phantom = 0
    total = 0
    for seed in (7, 11):
        audio = np.asarray(perform(seed=seed)[0], dtype=np.float64)
        monkeypatch.setattr(bb, "_opens_on_a_rise", real_test)
        for hit in [h.time for h in bb.detect_hits(audio, KIT_SR)][:8]:
            for after in (0.012, 0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.3):
                cut = int((hit + after) * KIT_SR)
                if cut >= audio.size - KIT_SR // 5:
                    continue
                buf = audio[cut:]
                # What the code did before: the opening exception always fired.
                if not phantom_at_zero(buf, lambda *_a: True):
                    continue
                total += 1
                still_phantom += phantom_at_zero(buf, real_test)
    monkeypatch.setattr(bb, "_opens_on_a_rise", real_test)
    assert total > 40, f"only {total} phantom-producing cuts to judge"
    rejected = 1.0 - still_phantom / total
    assert rejected > 0.7, f"only {rejected * 100:.0f}% of ring-outs rejected"


def test_trimming_a_beat_clip_into_a_hits_decay_adds_no_hit(tmp_path):
    """Through the studio: beat_view, tightening and conversion all saw it.

    Measured before the fix: 8 hits where 7 remain, the extra one at clip
    second 0.0, and `convert_clip_to_beatbox` wrote it into the pattern as a
    kick at beat 0.16 -- not even on the grid.
    """
    from tests.test_beat_studio import beatboxed, record_into
    from tests.test_sampler import GROOVE
    from tests.test_sampler import SR as KIT_SR

    studio = make(tmp_path)
    studio.project.settings.sample_rate = KIT_SR
    track = studio.add_beat_track()
    record_into(studio, track, beatboxed(studio, GROOVE))
    clip = studio.project.clips[-1]
    assert len(studio.beat_view(clip.id)["hits"]) == len(GROOVE)

    studio.trim_clip(clip.id, "start", clip.start_beat + 0.16)
    clip = studio.project.clip_by_id(clip.id)
    assert clip.source_start > 0.0

    hits = studio.beat_view(clip.id)["hits"]
    assert len(hits) == len(GROOVE) - 1, (
        f"{len(hits)} hits after trimming past the first one: "
        f"{[round(h['performed'], 3) for h in hits]}"
    )
    assert hits[0]["performed"] > 0.01, "a hit at the clip's own first sample"


# ==========================================================================
# F97 -- detect_hits converts the take once, not once per hit
# ==========================================================================
def perf_take(seconds: float, sr: int = SR) -> np.ndarray:
    y = np.zeros(int(seconds * sr), dtype=np.float32)
    n = int(0.12 * sr)
    t = np.arange(n) / sr
    body = np.sin(2 * np.pi * 85.0 * t) * np.exp(-t / 0.05)
    ramp = max(1, int(0.0015 * sr))
    body[:ramp] *= np.linspace(0.0, 1.0, ramp)
    at = 0.0
    while at * sr + n < y.size:
        i = int(at * sr)
        y[i:i + n] += body.astype(np.float32)
        at += 0.3
    y += (np.random.default_rng(5).standard_normal(y.size) * 0.0008).astype(np.float32)
    return y


def test_measure_is_never_handed_audio_it_has_to_convert(monkeypatch):
    """The whole of F97: `measure` began with its own `_mono(audio)`.

    Called once per onset with the take, that cast and copied the entire
    recording per hit -- 92 MB a time for 60 s at 192 kHz, O(hits x length)
    overall. Structural rather than timed, so it cannot go quiet on a fast
    machine: every call must get an array `_mono` hands straight back.
    """
    audio = perf_take(6.0)
    real = bb.measure
    conversions: list[bool] = []

    def spy(passed, sample_rate, start, end):
        conversions.append(bb._mono(passed) is not passed)
        return real(passed, sample_rate, start, end)

    monkeypatch.setattr(bb, "measure", spy)
    hits = bb.detect_hits(audio, SR)
    assert len(hits) > 10, "the take needs enough hits to matter"
    assert not any(conversions), (
        f"{sum(conversions)} of {len(conversions)} measure() calls had to "
        f"convert the whole take again"
    )


def test_detect_hits_cost_grows_with_the_take_not_with_its_square():
    """Eight times the take, with eight times the hits in it.

    Measured on the development machine at 44.1 kHz, 4 s (13 hits) against 32 s
    (107 hits): 0.010 s -> 0.299 s before the fix, a ratio of 29.5, and
    0.006 s -> 0.048 s after, a ratio of 8.0. Linear is 8, so the budget below
    leaves the fix 1.75x of headroom and still fails the version it replaced by
    more than 2x.
    """
    short, long = perf_take(4.0), perf_take(32.0)
    bb.detect_hits(short, SR)                     # warm numpy / caches

    def timed(buf) -> float:
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            bb.detect_hits(buf, SR)
            best = min(best, time.perf_counter() - started)
        return best

    ratio = timed(long) / max(timed(short), 1e-6)
    assert ratio < 14.0, f"eight times the take cost {ratio:.1f} times as much"


# ==========================================================================
# F98 -- MIDI import is linear in note count
# ==========================================================================
def brute_force_groups(notes):
    """`sounding_groups` as it was written: rescan every note per interval."""
    if not notes:
        return []
    edges = sorted({b for n in notes for b in (n.start_beat, n.end_beat)})
    groups = []
    for a, b in zip(edges, edges[1:]):
        span = b - a
        if span <= 1e-9:
            continue
        active = [n for n in notes
                  if n.start_beat <= a + 1e-9 and n.end_beat >= b - 1e-9]
        if len(active) < 2:
            continue
        shortest = min(n.end_beat - n.start_beat for n in active)
        if span >= imp.LEGATO_BEATS and span >= imp.LEGATO_FRACTION * shortest:
            groups.append(active)
    return groups


def notes_from(rows) -> list:
    from acapella.core.model import Note

    return [Note(s, e, p, 90) for s, e, p in rows]


CASES = [
    [],
    [(0.0, 1.0, 60)],
    [(0.0, 1.0, 60), (0.0, 1.0, 64), (0.0, 1.0, 67)],            # a chord
    [(0.0, 1.02, 60), (1.0, 2.0, 62)],                           # legato overlap
    [(0.0, 1.0, 60), (0.9, 2.0, 62)],                            # a real overlap
    [(0.0, 4.0, 48), (0.0, 1.0, 72), (1.0, 2.0, 74), (2.0, 3.0, 76)],
    [(0.0, 1.0, 60), (0.0, 1.0, 60)],                            # a unison
    [(0.0, 0.05, 60), (0.0, 2.0, 55)],                           # a grace note
    [(0.0, 2.0, 60), (0.5, 1.0, 64), (0.75, 1.5, 67), (1.0, 3.0, 55)],
]


@pytest.mark.parametrize("rows", CASES)
def test_the_swept_sounding_groups_answers_exactly_as_the_rescan_did(rows):
    notes = notes_from(rows)
    wanted = brute_force_groups(notes)
    got = imp.sounding_groups(notes)
    assert len(got) == len(wanted)
    for a, b in zip(wanted, got):
        assert [id(n) for n in a] == [id(n) for n in b], (
            "same notes, same order: callers key on identity"
        )


def test_sounding_groups_cost_grows_with_the_notes_not_with_their_square():
    """2N^2 comparisons: an 8000-note track froze the dialog for 4.2 s."""
    def track(count: int):
        rows = []
        for i in range(count):
            start = i * 0.25
            rows.append((start, start + 0.25, 60 + (i % 12)))
            rows.append((start, start + 0.25, 48 + (i % 12)))
        return notes_from(rows)

    small, large = track(500), track(2000)
    imp.sounding_groups(small)

    def timed(notes) -> float:
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            imp.sounding_groups(notes)
            best = min(best, time.perf_counter() - started)
        return best

    ratio = timed(large) / max(timed(small), 1e-6)
    assert ratio < 10.0, f"four times the notes cost {ratio:.1f} times as much"


def test_a_raw_track_computes_its_sounding_groups_once(monkeypatch):
    """`plan_for` asks twice per track, and the dialog again on every change."""
    raw = imp.RawTrack(index=0, notes=notes_from(CASES[-1]))
    calls = {"n": 0}
    real = imp.sounding_groups

    def counted(notes):
        calls["n"] += 1
        return real(notes)

    monkeypatch.setattr(imp, "sounding_groups", counted)
    first = raw.sounding_groups()
    assert raw.polyphony >= 2 and raw.chord_fraction() > 0.0
    assert raw.sounding_groups() is first
    assert calls["n"] == 1, f"computed {calls['n']} times for one track"


def test_the_memo_notices_when_the_notes_move(monkeypatch):
    """`build_parts` trims note ends in place, so a blind cache would lie."""
    raw = imp.RawTrack(index=0, notes=notes_from(CASES[-1]))
    before = raw.polyphony
    raw.notes[0].end_beat = 0.4          # what enforce_monophony does
    assert raw.sounding_groups() == imp.sounding_groups(raw.notes)
    assert raw.polyphony <= before


def test_lyrics_land_on_the_same_notes_the_scan_chose():
    """The bisect has to keep the old tie-breaks: the top note of a chord, and
    the earlier note when a syllable sits exactly between two."""
    raw = imp.RawTrack(index=0, notes=notes_from(
        [(0.0, 1.0, 60), (1.0, 2.0, 72), (1.0, 2.0, 67), (1.0, 2.0, 64),
         (2.0, 3.0, 62)]
    ))
    raw.notes.sort(key=lambda n: (n.start_beat, -n.pitch))
    raw.lyrics = [(0.0, "one"), (1.0, "two"), (1.5, "far"), (2.0, "three")]
    imp._attach_lyrics(raw)
    assert [(n.start_beat, n.pitch, n.lyric) for n in raw.notes] == [
        (0.0, 60, "one"), (1.0, 72, "two"), (1.0, 67, ""), (1.0, 64, ""),
        (2.0, 62, "three"),
    ], "the syllable belongs to the top note of the chord"

    # A syllable exactly between two notes, both inside CHORD_EPSILON * 2.
    between = imp.RawTrack(index=0, notes=notes_from([(0.0, 0.5, 60), (0.06, 0.5, 62)]))
    between.lyrics = [(0.03, "mid")]
    imp._attach_lyrics(between)
    assert [n.lyric for n in between.notes] == ["mid", ""], "ties go to the earlier note"


def test_attaching_lyrics_is_not_quadratic_in_note_count(tmp_path):
    """One `min()` over every note per syllable, which is how notation
    software exports arrive: 2.0 s inside load_midi at 4000 notes."""
    import mido

    tpb = 480

    def lyric_file(path: Path, count: int) -> Path:
        mid = mido.MidiFile(ticks_per_beat=tpb)
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
        for i in range(count):
            track.append(mido.MetaMessage("lyrics", text=f"la{i}", time=0))
            track.append(mido.Message("note_on", note=60 + (i % 12), velocity=90, time=0))
            track.append(mido.Message("note_off", note=60 + (i % 12), velocity=0,
                                      time=tpb // 4))
        mid.tracks.append(track)
        mid.save(str(path))
        return path

    small = lyric_file(tmp_path / "small.mid", 700)
    large = lyric_file(tmp_path / "large.mid", 2800)
    imp.load_midi(small)

    def timed(path) -> float:
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            result = imp.load_midi(path)
            best = min(best, time.perf_counter() - started)
        assert sum(1 for t in result.tracks for n in t.notes if n.lyric), "lyrics attach"
        return best

    ratio = timed(large) / max(timed(small), 1e-6)
    assert ratio < 10.0, f"four times the notes cost {ratio:.1f} times as much"


# ==========================================================================
# F99 -- a take shorter than one brightness window is not a crash
# ==========================================================================
# librosa says so itself for a buffer this short, once per case; that is the
# input under test, not something to fix.
@pytest.mark.filterwarnings("ignore:n_fft=.*is too large:UserWarning")
@pytest.mark.parametrize("sr", [48000, 192000])
@pytest.mark.parametrize("ms", [0.5, 1, 2, 5, 10, 20, 24, 25, 26])
def test_a_take_shorter_than_the_brightness_window_analyses_empty(sr, ms):
    """A WAV truncated by a crash while the recorder was writing.

    `brightness_curve` guarded on the ORIGINAL sample count (64 samples =
    0.33 ms at 192 kHz) but windowed the RESAMPLED signal with 25 ms of it, so
    `Renderer.analyse_take` raised a numpy shape error instead of returning an
    empty analysis.
    """
    rng = np.random.default_rng(11)
    y = (rng.standard_normal(max(1, int(ms / 1000.0 * sr))) * 0.2).astype(np.float32)
    result = an.analyze(y, sr)
    assert result.sample_rate == sr
    assert result.duration == pytest.approx(y.size / sr)
    assert result.sibilants == []


@pytest.mark.parametrize("ms", [0.5, 2, 10, 24])
def test_brightness_curve_answers_zero_for_a_short_buffer(ms):
    sr = 192000
    y = (np.random.default_rng(12).standard_normal(int(ms / 1000.0 * sr)) * 0.2)
    times = np.linspace(0.0, ms / 1000.0, 7)
    curve = an.brightness_curve(y.astype(np.float32), sr, times)
    assert curve.shape == times.shape
    assert np.all(curve == 0.0)
