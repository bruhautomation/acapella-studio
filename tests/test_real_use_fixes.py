"""Bugs found by driving the real app (tools/e2e/smoke.py), pinned down here so they stay fixed."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings, PitchMode  # noqa: E402
from acapella.dsp import analysis, correct  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from tests.test_correction import phrase  # noqa: E402
from tests.test_psola import SR  # noqa: E402


def test_written_part_target_with_nothing_written_tunes_to_the_nearest_note():
    """Every Auto-tune preset targets the written part. On a take with no written notes (a new
    song, an imported vocal) they used to do nothing at all."""
    sharp = midi_to_hz(67) * 2 ** (0.4 / 12)          # G4, 40 cents sharp
    y = phrase([(float(sharp), 1.0)])
    clip = analysis.analyze(y, SR)
    settings = CorrectionSettings(enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.0)
    result = correct.build_ratio_curve(clip, settings, [])
    moved = float(np.median(result.corrected_midi[clip.f0.voiced])) - float(np.median(result.original_midi[clip.f0.voiced]))
    assert moved == pytest.approx(-0.4, abs=0.08)


def test_written_part_target_leaves_unwritten_notes_alone_when_a_part_exists():
    """With a written part, a note that has nothing written under it is still left as sung."""
    sharp = midi_to_hz(67) * 2 ** (0.4 / 12)
    y = phrase([(float(sharp), 1.0)])
    clip = analysis.analyze(y, SR)
    settings = CorrectionSettings(enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.0)
    elsewhere = [correct.RefNote(30.0, 31.0, 60)]
    result = correct.build_ratio_curve(clip, settings, elsewhere)
    assert np.allclose(result.ratio, 1.0)


def _studio(tmp_path: Path):
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    session = Session.new("Real use")
    session.save(tmp_path / "Real use.acapproj")
    return Studio(session)


def test_import_audio_puts_files_on_the_track_end_to_end(tmp_path):
    studio = _studio(tmp_path)
    track = studio.add_track("Vocal")
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    sf.write(str(a), np.zeros(48000, dtype=np.float32), 48000)       # 1 s = 2 beats at 120
    sf.write(str(b), np.zeros(24000, dtype=np.float32), 48000)
    ids = studio.import_audio(track.id, [a, b, tmp_path / "notes.txt"], start_beat=4.0)
    clips = [studio.project.clip_by_id(i) for i in ids]
    assert [c.track_id for c in clips] == [track.id, track.id]
    assert [round(c.start_beat, 3) for c in clips] == [4.0, 6.0]
    # One undo step takes both back.
    studio.undo()
    assert not studio.project.clips


def test_an_imported_file_is_offered_as_a_take_of_your_own(tmp_path):
    """Arrange my melody and the AI voice dialogs list "voice takes"; an imported file must be one."""
    from acapella.core.ai_voice import voice_takes

    studio = _studio(tmp_path)
    track = studio.add_track("Vocal")
    wav = tmp_path / "melody.wav"
    sf.write(str(wav), np.zeros(48000, dtype=np.float32), 48000)
    (cid,) = studio.import_audio(track.id, [wav])
    assert cid in [c for _label, c in voice_takes(studio)]


def test_play_with_the_metronome_on_runs_until_stop(tmp_path, monkeypatch):
    """A new song is empty, so Play stopped at its end after three bars, metronome and all."""
    studio = _studio(tmp_path)
    calls = []
    monkeypatch.setattr(studio.engine, "play", lambda start, stop=None: calls.append((start, stop)))
    studio.audio.ready = True
    studio.project.settings.click_enabled = True
    studio.play(0.0)
    assert calls and calls[-1][1] is None
    studio.project.settings.click_enabled = False
    studio.play(0.0)
    assert calls[-1][1] is not None


def _mixer(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    from PySide6.QtWidgets import QApplication
    from acapella.ui.mixer import MixerView

    app = QApplication.instance() or QApplication([])
    studio = _studio(tmp_path)
    return app, studio, MixerView


def test_the_notes_sung_blend_shows_only_on_a_part_with_written_notes(tmp_path):
    """On a plain vocal track the NOTES <-> SUNG slider moved and nothing changed."""
    app, studio, MixerView = _mixer(tmp_path)
    track = studio.add_track("Vocal")
    view = MixerView(studio)
    app.processEvents()
    assert view.strips[track.id].blend.isHidden()
    part = studio.project.part_for_track(track)
    studio.add_score_notes(part.id, [(0, 1, 60)])
    view.refresh()
    app.processEvents()
    assert not view.strips[track.id].blend.isHidden()


def test_a_strip_fader_reads_in_db_and_double_click_resets_it(tmp_path):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    app, studio, MixerView = _mixer(tmp_path)
    track = studio.add_track("Vocal")
    view = MixerView(studio)
    strip = view.strips[track.id]
    strip.fader.setValue(-65)
    assert strip.readout.text() == "-6.5 dB" and track.gain_db == pytest.approx(-6.5)
    for control in (strip.fader, strip.pan):
        ev = QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(5, 5), QPointF(5, 5),
                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        if control is strip.pan:
            control.setValue(40)
        app.sendEvent(control, ev)
        assert control.value() == 0
    assert track.gain_db == 0.0 and track.pan == 0.0


def test_surge_xt_effects_is_not_offered_as_an_instrument():
    """The instrument picker listed "Surge XT Effects" under Synths: it matched Surge XT's catalogue
    entry, and choosing it played nothing."""
    from acapella.fx import plugin_library as lib

    assert lib.category_for("Surge XT") == lib.SYNTHS
    assert lib.category_for("Surge XT Effects") not in lib.INSTRUMENT_TYPES
    assert lib.named_effect("Surge XT Effects") and not lib.named_effect("Surge XT")


def test_a_new_song_is_not_shown_at_the_last_songs_zoom(tmp_path):
    """Zoomed in on one song, File > New song opened the empty song showing two bars."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    from PySide6.QtWidgets import QApplication
    from acapella.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    studio = _studio(tmp_path)
    win = MainWindow(studio)
    try:
        win.resize(1600, 1000)
        win.show()
        app.processEvents()
        default = win.arrangement.lanes.px_per_beat
        win.arrangement.zoom(4.0)
        assert win.arrangement.lanes.px_per_beat > default * 3
        studio.session._dirty = False
        studio.new_project()
        app.processEvents()
        # Eight bars (32 beats) or more across the view: near the default, nowhere near 4x.
        assert win.arrangement.lanes.px_per_beat < default * 2
        win.arrangement.zoom(4.0)
        before = win.arrangement.lanes.px_per_beat
        studio.add_track("Vocal")                       # an ordinary edit keeps the zoom
        app.processEvents()
        assert win.arrangement.lanes.px_per_beat == before
    finally:
        win._timer.stop()
        studio.session._dirty = False
        win.close()
        studio.engine.close()


def _vst3_state(payload: bytes) -> str:
    """A VST3 state shaped as the audio server returns it: JUCE's XML wrapper around
    its 6-bit text form of the plug-in's bytes, all of it base64."""
    import base64

    from acapella.fx.plugins import _juce_text

    xml = (b'VC2!\x15\x14\t\x00<?xml version="1.0" encoding="UTF-8"?> <VST3PluginState><IComponent>'
           + _juce_text(payload).encode() + b"</IComponent></VST3PluginState>\x00")
    return base64.b64encode(xml).decode()


def test_a_vst3_state_is_stored_packed_and_reopens_exactly(tmp_path):
    """Found in real use: one Surge XT added 793 KB to song.acap. The song now keeps
    the state packed (to about 40 KB for Surge) and reads back the very same state."""
    from acapella.core.model import InstrumentSlot, Track
    from acapella.core.session import Session

    wave = np.round(np.sin(np.linspace(0, 40 * np.pi, 2048)) * 30000).astype(np.int16).tobytes()
    state = _vst3_state(b"sub3" + wave * 40)          # a patch with its wavetables
    session = Session.new("Packed")
    session.project.tracks.append(Track(id="t1", name="Synth", kind="instrument",
                                        instrument=InstrumentSlot(kind="vst3", plugin_state=state)))
    song = session.save(tmp_path / "Packed")
    assert song.stat().st_size < len(state) / 4
    again = Session.open(song.parent)
    assert again.project.tracks[-1].instrument.plugin_state == state
    assert session.project.tracks[-1].instrument.plugin_state == state, "the song in memory is untouched"


def test_a_state_that_will_not_pack_is_stored_as_it_is():
    import base64

    from acapella.fx.plugins import pack_state, plain_state

    noise = base64.b64encode(np.random.default_rng(1).bytes(30_000)).decode()
    assert pack_state(noise) == noise
    assert pack_state("c2hvcnQ=") == "c2hvcnQ="
    assert plain_state(pack_state(_vst3_state(bytes(range(256)) * 200))) == _vst3_state(bytes(range(256)) * 200)
