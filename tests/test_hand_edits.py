"""Hand edits are instructions, not suggestions.

Dragging a note in the pitch editor has to move it *exactly* where it was
dropped: not scaled by Strength, not vetoed by the "Max move" guard, with or
without a written note under it, and whether or not automatic correction is on.
Every test here measures the pitch of the rendered audio, because the bug these
cover was that the edit was stored perfectly and then thrown away at render.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings, PitchMode  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import hz_to_midi, midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR, sing_part  # noqa: E402


def render(studio):
    return Renderer(studio.session).render(
        RenderRequest(end_beat=8.0, tail_seconds=0.05)
    ).audio


def pitch_between(audio, start_s, end_s) -> float:
    seg = audio[int(start_s * SR):int(end_s * SR)]
    seg = seg.mean(axis=1) if seg.ndim > 1 else seg
    hz = an.analyze_f0(seg, SR).median_hz()
    return float(hz_to_midi(hz)) if hz > 0 else float("nan")


def sung_note(studio, clip, index=1):
    """The analysed note we are going to drag, and its key."""
    analysis = Renderer(studio.session).analyse(clip)
    note = analysis.notes[index]
    return note, note_key_for(analysis, note)


def heard(studio, note) -> float:
    middle = note.start + note.duration * 0.5
    return pitch_between(render(studio), middle - 0.08, middle + 0.08)


def drag(tmp_path, semitones, **settings):
    """Drag one note by ``semitones`` and return (what it was, what we hear)."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.correction = CorrectionSettings(**settings)
    note, key = sung_note(studio, clip)
    clip.note_edit(key).pitch = float(semitones)
    return note.midi, heard(studio, note)


MIDI_ON = dict(enabled=True, mode=PitchMode.MIDI, vibrato_retain=0.0)


def test_a_hand_move_is_not_scaled_by_strength(tmp_path):
    """Strength is for the automatic pass; a drag means what it says."""
    sung, got = drag(tmp_path, 2.0, strength=0.85, **MIDI_ON)
    assert got == pytest.approx(sung + 2.0, abs=0.3)


def test_a_hand_move_beyond_the_max_move_guard_still_applies(tmp_path):
    """The guard is there to skip notes the score disagrees with, not to
    overrule the person doing the editing."""
    sung, got = drag(tmp_path, 5.0, strength=1.0, max_shift_semitones=4.0, **MIDI_ON)
    assert got == pytest.approx(sung + 5.0, abs=0.3)


def test_shift_up_an_octave_works(tmp_path):
    sung, got = drag(tmp_path, 12.0, strength=1.0, max_shift_semitones=4.0, **MIDI_ON)
    assert got == pytest.approx(sung + 12.0, abs=0.4)


def test_a_note_can_be_moved_down_too(tmp_path):
    sung, got = drag(tmp_path, -7.0, strength=1.0, **MIDI_ON)
    assert got == pytest.approx(sung - 7.0, abs=0.3)


def test_a_hand_move_works_with_automatic_correction_switched_off(tmp_path):
    """Dragging a note must not require switching the whole clip on."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.correction = CorrectionSettings(enabled=False)
    note, key = sung_note(studio, clip)
    clip.note_edit(key).pitch = 3.0
    assert heard(studio, note) == pytest.approx(note.midi + 3.0, abs=0.3)


def test_a_hand_move_works_where_nothing_is_written(tmp_path):
    """Ad-libs and extra syllables have no note in the score to aim at."""
    studio = make(tmp_path)
    for part in studio.project.score.parts:
        part.notes.clear()
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.correction = CorrectionSettings(strength=1.0, **MIDI_ON)
    note, key = sung_note(studio, clip)
    clip.note_edit(key).pitch = 2.0
    assert heard(studio, note) == pytest.approx(note.midi + 2.0, abs=0.3)


def test_only_the_dragged_note_moves(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    first, second = analysis.notes[0], analysis.notes[1]
    clip.note_edit(note_key_for(analysis, second)).pitch = 4.0

    audio = render(studio)
    early = first.start + first.duration * 0.5
    late = second.start + second.duration * 0.5
    assert pitch_between(audio, early - 0.06, early + 0.06) == pytest.approx(
        first.midi, abs=0.3), "the neighbour must be untouched"
    assert pitch_between(audio, late - 0.08, late + 0.08) == pytest.approx(
        second.midi + 4.0, abs=0.3)


def test_a_bypassed_note_keeps_its_vibrato(tmp_path):
    """"Leave it alone" has to mean the singing as well as the pitch."""
    studio = make(tmp_path)
    # voice_like's vibrato is a fraction of the frequency, so convert: this is
    # half a semitone either way, which is what a singer actually does.
    depth = 2.0 ** (0.5 / 12.0) - 1.0
    audio_in = np.concatenate([
        voice_like(float(midi_to_hz(60)), 1.2, sr=SR, vibrato=depth),
        np.zeros(int(SR * 0.1), dtype=np.float32),
        voice_like(float(midi_to_hz(62)), 1.2, sr=SR, vibrato=depth),
    ])
    _take, clip = add_audio(studio, audio_in)
    analysis = Renderer(studio.session).analyse(clip)
    note = analysis.notes[0]
    key = note_key_for(analysis, note)

    def wobble(rendered):
        lo = int((note.start + 0.15) * SR)
        hi = int((note.start + note.duration - 0.15) * SR)
        seg = rendered[lo:hi]
        seg = seg.mean(axis=1) if seg.ndim > 1 else seg
        track = an.analyze_f0(seg, SR)
        midi = np.asarray(hz_to_midi(track.f0), dtype=float)
        midi = midi[np.isfinite(midi)]
        return float(np.std(midi)) if midi.size else 0.0

    clip.correction = CorrectionSettings(enabled=False)
    natural = wobble(render(studio))

    # Flatten everything: the note we bypassed must keep its wobble anyway.
    clip.correction = CorrectionSettings(
        enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.0,
    )
    clip.note_edit(key).bypass = True
    assert wobble(render(studio)) == pytest.approx(natural, rel=0.45)


def test_the_editor_does_not_switch_correction_on_behind_your_back(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    QApplication.instance() or QApplication([])
    from acapella.core.studio import Studio
    from acapella.ui.pitch_editor import PitchEditor

    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.correction = CorrectionSettings(enabled=False)
    assert isinstance(studio, Studio)

    editor = PitchEditor(studio)
    editor.clip_id = clip.id
    editor._set_offset("", "1.000", 2.0)
    assert clip.note_edits["1.000"].pitch == 2.0
    assert not clip.correction.enabled, "one note must not retune the whole clip"


# --------------------------------------------------------------------------
# Autosave
# --------------------------------------------------------------------------
def test_the_project_saves_itself_after_an_edit(tmp_path):
    import json

    studio = make(tmp_path)
    song = studio.session.folder / "song.acap"
    before = json.loads(song.read_text(encoding="utf-8"))
    assert not before["tracks"][0]["mute"]

    studio.session.begin("mute")
    studio.project.tracks[0].mute = True
    studio.session.commit("tracks")
    assert studio.session.dirty

    assert not studio.autosave_if_due(), "not straight away"
    assert studio.autosave_if_due(force=True)
    assert not studio.session.dirty
    after = json.loads(song.read_text(encoding="utf-8"))
    assert after["tracks"][0]["mute"] is True


def test_autosave_does_nothing_before_the_project_has_a_folder(tmp_path):
    from acapella.core.studio import Studio

    studio = Studio(Session.new("Unsaved"))
    studio.session.begin("x")
    studio.project.name = "Changed"
    studio.session.commit("project")
    assert studio.autosave_if_due(force=True) is False


def _flat_take(tmp_path, cents_flat, **settings):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, cents_flat))
    clip.correction = CorrectionSettings(**settings)
    note, key = sung_note(studio, clip)
    renderer = Renderer(studio.session)
    written = next(r.midi for r in renderer.reference_notes(clip)
                   if r.start <= note.start + note.duration * 0.5 <= r.end)
    return studio, clip, note, key, written


def test_dragging_a_flat_note_onto_its_written_note_lands_on_it(tmp_path):
    """A note sung two semitones flat, with auto-tune on, dragged up two onto the
    written note: it must be heard *on* the written note. It used to be pulled
    onto the target by the automatic pass and then moved up two more on top, so
    it sounded two semitones sharp while its blob sat in the box."""
    studio, clip, note, key, written = _flat_take(tmp_path, 200.0, strength=1.0, **MIDI_ON)
    assert note.midi == pytest.approx(written - 2.0, abs=0.3)
    clip.note_edit(key).pitch = 2.0
    assert heard(studio, note) == pytest.approx(written, abs=0.3)


def test_the_line_you_hear_in_the_editor_is_the_rendered_pitch(tmp_path):
    """The editor's white line and the audio come from one curve: measure both."""
    from acapella.dsp import correct as co

    studio, clip, note, key, written = _flat_take(tmp_path, 200.0, strength=1.0, **MIDI_ON)
    clip.note_edit(key).pitch = 2.0
    renderer = Renderer(studio.session)
    analysis = renderer.analyse(clip)
    result = co.build_ratio_curve(analysis, renderer._correction_for(clip),
                                  renderer.reference_notes(clip), clip.note_edits)
    middle = note.start + note.duration * 0.5
    i = int(np.searchsorted(result.times, middle))
    line = float(np.nanmedian(result.corrected_midi[i - 5:i + 5]))
    assert line == pytest.approx(written, abs=0.2)
    assert heard(studio, note) == pytest.approx(line, abs=0.3)


def test_a_fine_drag_is_kept_to_the_cent_with_auto_tune_on(tmp_path):
    """Alt-drags move in cents: the automatic pass must not round them away."""
    studio, clip, note, key, written = _flat_take(tmp_path, 0.0, strength=1.0, **MIDI_ON)
    clip.note_edit(key).pitch = 0.5
    assert heard(studio, note) == pytest.approx(note.midi + 0.5, abs=0.2)
