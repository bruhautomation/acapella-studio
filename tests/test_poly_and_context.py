"""Instrument parts and melodic patterns hold chords; the window shows only what a
part uses (no Beat Box or Pitch for an instrument, no Mic input on its header)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core import score_edit  # noqa: E402
from acapella.core.model import Project, ScorePart  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


def _span(part, lo=0.0, hi=4.0):
    return sorted((n.start_beat, n.end_beat, n.pitch) for n in part.notes if lo <= n.start_beat < hi)


def test_an_instrument_part_keeps_its_chords(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    part = studio.project.part_for_track(track)
    assert part.polyphonic
    studio.add_score_notes(part.id, [(0, 4, 60), (0, 4, 64), (0, 4, 67)])
    assert _span(studio.project.part_for_track(track)) == [(0, 4, 60), (0, 4, 64), (0, 4, 67)]
    # The same key again cuts the held one, as a keyboard would.
    studio.add_score_notes(part.id, [(2, 3, 64)])
    assert _span(studio.project.part_for_track(track)) == [(0, 2, 64), (0, 4, 60), (0, 4, 67), (2, 3, 64)]


def test_a_sung_part_stays_one_note_at_a_time(tmp_path):
    studio = make(tmp_path)
    voice = studio.project.tracks[0]
    part = studio.project.part_for_track(voice)
    assert not part.polyphonic
    studio.add_score_notes(part.id, [(0, 4, 60), (0, 4, 64)])
    assert [p for _a, _b, p in _span(studio.project.part_for_track(voice))] == [64]


def test_moving_a_chord_note_does_not_eat_the_chord(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    part = studio.project.part_for_track(track)
    studio.add_score_notes(part.id, [(0, 2, 60), (0, 2, 64), (2, 4, 62)])
    part = studio.project.part_for_track(track)
    top = next(n for n in part.notes if n.pitch == 64)
    studio.move_score_notes(part.id, [top.id], 0.0, 3)                # 64 -> 67, still over 60
    assert [p for _a, _b, p in _span(studio.project.part_for_track(track), 0, 2)] == [60, 67]


def test_melodic_patterns_are_polyphonic(tmp_path):
    studio = make(tmp_path)
    pat = studio.create_note_pattern("Chords", bars=1)
    studio.add_score_notes(pat.id, [(0, 4, 57), (0, 4, 60), (0, 4, 64)])
    assert len(studio.project.pattern_by_id(pat.id).notes) == 3


def test_recorded_midi_chords_land_whole(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    result = RecordResult(path=tmp_path / "x.wav", start_frame=0, frames=0, sample_rate=48000, channels=0,
                          latency_samples=0, midi_notes=[[60, 0.0, 1.0, 100], [64, 0.0, 1.0, 90],
                                                         [67, 0.01, 1.0, 80]])
    studio._takes_from_recording(result, {"tracks": [], "midi_tracks": [track.id], "section_id": "",
                                          "record_beat": 0.0, "start_beat": 0.0, "stamp": "t"})
    assert sorted(n.pitch for n in studio.project.part_for_track(track).notes) == [60, 64, 67]


def test_older_instrument_parts_become_polyphonic_on_open(tmp_path):
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    data = to_jsonable(studio.project)
    for p in data["score"]["parts"]:
        p.pop("polyphonic", None)                    # as saved before polyphony
    project = from_jsonable(Project, json.loads(json.dumps(data)))
    assert not project.part_for_track(project.track_by_id(track.id)).polyphonic
    fresh = Studio(Session(project))
    assert fresh.project.part_for_track(fresh.project.track_by_id(track.id)).polyphonic
    assert not score_edit.is_polyphonic(ScorePart())


def test_the_header_and_tabs_follow_the_kind_of_part(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui.main_window import MainWindow

    QApplication.instance() or QApplication(["test"])
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    studio = make(tmp_path)
    keys = studio.add_instrument_track("Keys", preset="organ")
    window = MainWindow(studio)
    window.arrangement.refresh()
    header = window.arrangement.headers.headers[keys.id]
    header.refresh()
    assert header.input.isHidden() and header.guide.isHidden() and header.takes_pill.isHidden()
    assert not header.instrument_button.isHidden() and "Organ" in header.instrument_button.text()
    def shown():
        """The tabs on the bar plus the Editor's pages on its switch."""
        tabs = {window.tabs.tabText(i) for i in range(window.tabs.count()) if window.tabs.isTabVisible(i)}
        return tabs | {b.text() for b in window.editor.buttons.values() if not b.isHidden()}

    window._track_selected(keys.id)
    visible = shown()
    assert "Beat Box" not in visible and "Pitch" not in visible
    assert "Notes" in visible and "Mixer" in visible
    voice = studio.project.tracks[0]
    window._track_selected(voice.id)
    visible = shown()
    assert {"Notes", "Pitch"} <= visible and "Beat Box" not in visible
    window._open_beatbox("")                             # asked for: it shows
    assert window.tabs.widget_visible(window.beatbox)
    voice_header = window.arrangement.headers.headers[voice.id]
    assert voice_header.instrument_button.isHidden()
    assert voice_header.input.isHidden()                # one microphone: nothing to choose
    studio.input_choices = lambda every=False: 2
    voice_header.refresh()
    assert not voice_header.input.isHidden()            # an interface with two sockets: a choice
    strip = window.mixer.strips[keys.id]
    assert strip.blend.isHidden()
    assert not window.mixer.strips[voice.id].blend.isHidden()
    studio.shutdown()
