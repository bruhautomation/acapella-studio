"""Arrange my melody reads a take as the Pitch editor shows it, on the song's own grid, and nothing in a
song is ever before bar 1 (Ben, Dec 2026)."""
from __future__ import annotations

import numpy as np
import pytest

from acapella.compose import arranger as A
from acapella.core.model import Note, NoteEdit, Section
from acapella.core.studio_common import bar_one_on_beat_zero
from acapella.core.timebase import TempoEvent
from tests.test_clip_edit import SR, add_audio, make


def _sung(pitches, seconds=0.5, gap=0.04):
    """One sine note per pitch, ``seconds`` apart, with a short breath between."""
    out = []
    for p in pitches:
        n = int(SR * (seconds - gap))
        t = np.arange(n) / SR
        f = 440.0 * 2 ** ((p - 69) / 12)
        env = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.02)
        out += [0.25 * env * np.sin(2 * np.pi * f * t), np.zeros(int(SR * gap))]
    return np.concatenate(out + [np.zeros(SR // 2)]).astype(np.float32)


def _melody_studio(tmp_path, pitches):
    studio = make(tmp_path)
    p = studio.project
    for part in p.score.parts:
        part.notes = []
    p.score.tempo_map.events = [TempoEvent(0.0, 120.0)]
    _take, clip = add_audio(studio, _sung(pitches), track_index=0)
    clip.correction.enabled = False
    clip.quantize.enabled = False
    return studio, clip


def test_the_notes_are_the_pitch_editors_with_its_corrections(tmp_path):
    studio, clip = _melody_studio(tmp_path, [60, 62, 64, 60])
    r = studio.renderer
    got = A.heard_melody(r, studio.project, clip)
    assert [row[2] for row in got["notes"]] == [60, 62, 64, 60]
    assert [round(row[0] * 2) / 2 for row in got["notes"]] == [0.0, 0.5, 1.0, 1.5]
    # a hand move in the Pitch editor (the third note up a semitone) is what the arranger hears
    an = r.analyse(clip)
    from acapella.dsp import correct as co

    third = an.notes[2]
    clip.note_edits[co.note_key_for(an, third)] = NoteEdit(pitch=1.0)
    got = A.heard_melody(r, studio.project, clip)
    assert [row[2] for row in got["notes"]] == [60, 62, 65, 60]
    # on the song's own grid: 120 BPM, a note per beat from bar 1
    notes = A.melody_notes(got, studio.project.score.tempo_map, offset_beat=clip.start_beat, snap=False, grid=0.5)
    assert [(n.start_beat, n.pitch) for n in notes] == [(0.0, 60), (1.0, 62), (2.0, 65), (3.0, 60)]


def test_a_song_saved_with_a_lead_in_starts_on_bar_one(tmp_path):
    studio, _clip = _melody_studio(tmp_path, [60])
    p = studio.project
    tm = p.score.tempo_map
    p.score.parts[0].notes = [Note(2.0, 3.0, 60), Note(6.0, 7.0, 64)]   # a two-beat pickup, bar 1 at beat 6
    p.clips[0].start_beat = 2.0
    p.sections[:] = [Section(name="Verse", start_beat=6.0, end_beat=14.0)]
    tm.bar_origin_beat = 6.0
    moved = bar_one_on_beat_zero(p)
    assert moved == pytest.approx(-2.0)
    assert tm.bar_origin_beat == 0.0
    assert [n.start_beat for n in p.score.parts[0].notes] == [0.0, 4.0]      # the pickup ends bar 1
    assert tm.beat_to_bar(4.0) == (1, 0.0)                                   # the old bar 1 is a bar line
    assert p.clips[0].start_beat == pytest.approx(0.0) and p.sections[0].start_beat == 4.0
    assert bar_one_on_beat_zero(p) == 0.0                                    # and once is enough


def test_a_take_recorded_in_strata_keeps_the_songs_tempo_meter_and_place(tmp_path):
    """Ben's screenshot: a take sung to the click in 4/4 came out of the wizard in 3/4, stretched ("WARP")
    and moved. A recorded take keeps the song's grid; the take is not touched."""
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.ui.arrange_wizard import ArrangeWizard

    app = QApplication.instance() or QApplication([])
    studio, clip = _melody_studio(tmp_path, [60, 62, 64, 65, 67, 69, 71, 72])
    p = studio.project
    for track in p.tracks[1:]:
        studio.delete_track(track.id)                      # a song with just this take, as Ben had it
    take = p.take_by_id(clip.take_id)
    take.input_name = "Microphone (Yeti Stereo Microphone)"
    clip.follow_tempo, clip.source_bpm = True, 120.0
    w = ArrangeWizard(studio, clip_id=clip.id)
    w._enter_source()
    assert not w.find_tempo.isChecked()
    w._next()
    end = time.time() + 60
    while w._running and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    tm = p.score.tempo_map
    assert [(e.beat, e.bpm) for e in tm.events] == [(0.0, 120.0)]
    assert (tm.signatures[0].numerator, tm.signatures[0].denominator) == (4, 4) and tm.bar_origin_beat == 0.0
    assert p.clip_by_id(clip.id).start_beat == 0.0 and renderer_is_identity(studio, clip)
    part = p.score.part_by_id(p.track_by_id(clip.track_id).part_id)
    assert [round(n.start_beat, 2) for n in part.notes] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    w.reject()


def renderer_is_identity(studio, clip) -> bool:
    return studio.renderer.warp_points(studio.project.clip_by_id(clip.id)) is None


def test_a_notes_fading_tail_does_not_pull_the_next_note_early(tmp_path):
    """The Pitch editor splits a note's last ~60 ms off as its level falls into a breath. Joined to the
    next note, that tail made every note after a breath start a sixth of a beat early (and a twelfth-beat
    grid then put them on triplets). It belongs to the note it ends."""
    studio = make(tmp_path)
    p = studio.project
    for part in p.score.parts:
        part.notes = []
    p.score.tempo_map.events = [TempoEvent(0.0, 120.0)]
    melody = [(67, 1), (67, 1), (69, 2), (67, 2), (72, 2), (71, 4)]
    out = []
    for midi, beats in melody:
        dur, gap = beats * 0.5, 0.06
        t = np.arange(int(dur * SR)) / SR
        f0 = 440.0 * 2 ** ((midi - 69) / 12) * (1.0 + 0.006 * np.sin(2 * np.pi * 5.5 * t))
        phase = 2 * np.pi * np.cumsum(f0) / SR
        tone = sum((0.8 ** k) * np.sin(k * phase) for k in range(1, 12))
        env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, np.maximum(0.0, (dur - gap - t) / 0.05))
        out.append(tone * env)
    x = np.concatenate(out + [np.zeros(SR // 2)])
    x = (0.25 * x / np.max(np.abs(x))).astype(np.float32)
    _take, clip = add_audio(studio, x, track_index=0)
    clip.correction.enabled = False
    clip.quantize.enabled = False
    got = A.heard_melody(studio.renderer, p, clip)
    notes = A.melody_notes(got, p.score.tempo_map, offset_beat=clip.start_beat, snap=False)
    assert [(n.start_beat, n.pitch) for n in notes] == [(0.0, 67), (1.0, 67), (2.0, 69), (4.0, 67), (6.0, 72),
                                                         (8.0, 71)]
