"""Sections found and named from the music: markers first, else phrases + repetition + lyrics."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.core import form  # noqa: E402
from acapella.core.model import Marker, Note, PartRole, ScorePart  # noqa: E402
from acapella.core.timebase import TempoMap  # noqa: E402

TM = TempoMap()                                   # 120 BPM, 4/4, bar = 4 beats

VERSE_TUNE = [60, 62, 64, 62, 60, 62, 64, 67]     # one note per bar pair, as a simple line
CHORUS_TUNE = [67, 69, 71, 72, 71, 69, 67, 65]
BRIDGE_TUNE = [57, 59, 60, 59, 57, 55, 57, 59]
VERSE_CHORDS = [(48, 52, 55), (53, 57, 60), (55, 59, 62), (48, 52, 55)]
CHORUS_CHORDS = [(53, 57, 60), (55, 59, 62), (52, 55, 59), (57, 60, 64)]
BRIDGE_CHORDS = [(50, 53, 57), (52, 56, 59), (49, 53, 56), (54, 57, 61)]


def _section(melody, backing, chords, tune, words, start_bar, bars=8, rest_at_end=True):
    """Fill ``bars`` bars from ``start_bar``: the tune (one note per bar, words on it)
    over held chords, with every part resting for the last beat and a half."""
    for k in range(bars):
        beat = (start_bar + k) * 4.0
        end = beat + (2.5 if (rest_at_end and k == bars - 1) else 4.0)
        pitch = tune[k % len(tune)]
        lyric = words[k % len(words)] if words else ""
        # Two notes a bar so the melody has a shape.
        melody.notes.append(Note(start_beat=beat, end_beat=beat + 2.0, pitch=pitch, lyric=lyric))
        melody.notes.append(Note(start_beat=beat + 2.0, end_beat=end, pitch=pitch + 2,
                                 lyric=(words[(k + 1) % len(words)] if words else "")))
        chord = chords[k % len(chords)]
        for part, p in zip(backing, chord):
            part.notes.append(Note(start_beat=beat, end_beat=end, pitch=p, lyric="ooh" if words else ""))


def _song():
    lead = ScorePart(name="Lead", role=PartRole.LEAD)
    backing = [ScorePart(name=n, role=r) for n, r in
               (("Alto", PartRole.ALTO), ("Tenor", PartRole.TENOR), ("Bass", PartRole.BASS))]
    verse1 = "when the night is long and the road runs on forever more".split()
    verse2 = "every star above us keeps a light for those who wander far".split()
    verse3 = "now the morning breaks and all the shadows fall away from me".split()
    chorus = "hold on hold on we are almost home tonight".split()
    bridge = "and if the river rises we will build a boat".split()
    bar = 0
    # Intro: backing only, no words, no tune.
    for k in range(4):
        for part, p in zip(backing, VERSE_CHORDS[k % 4]):
            part.notes.append(Note(start_beat=(bar + k) * 4.0, end_beat=(bar + k) * 4.0 + (2.5 if k == 3 else 4.0),
                                   pitch=p, lyric="ooh"))
    bar += 4
    for tune, chords, words in ((VERSE_TUNE, VERSE_CHORDS, verse1), (CHORUS_TUNE, CHORUS_CHORDS, chorus),
                                (VERSE_TUNE, VERSE_CHORDS, verse2), (CHORUS_TUNE, CHORUS_CHORDS, chorus),
                                (BRIDGE_TUNE, BRIDGE_CHORDS, bridge), (VERSE_TUNE, VERSE_CHORDS, verse3),
                                (CHORUS_TUNE, CHORUS_CHORDS, chorus)):
        _section(lead, backing, chords, tune, words, bar)
        bar += 8
    for k in range(4):                                    # outro: backing, wordless
        for part, p in zip(backing, CHORUS_CHORDS[k % 4]):
            part.notes.append(Note(start_beat=(bar + k) * 4.0, end_beat=(bar + k) * 4.0 + 4.0, pitch=p,
                                   lyric="mm"))
    bar += 4
    return [lead, *backing], bar * 4.0


def _names(sections):
    return [(s.name, int(s.start_beat // 4) + 1) for s in sections]


def test_a_pop_form_is_found_and_named():
    parts, end = _song()
    found = form.detect(parts, TM, end, [])
    assert _names(found) == [
        ("Intro", 1), ("Verse 1", 5), ("Chorus 1", 13), ("Verse 2", 21), ("Chorus 2", 29),
        ("Bridge", 37), ("Verse 3", 45), ("Chorus 3", 53), ("Outro", 61)]
    assert found[0].start_beat == 0.0 and found[-1].end_beat >= end
    assert all(a.end_beat == b.start_beat for a, b in zip(found, found[1:]))      # no gaps
    assert found[2].color == form.COLOURS["Chorus"]


def test_named_marks_win():
    parts, end = _song()
    marks = [Marker(0.0, "INTRO"), Marker(16.0, "Verse I"), Marker(48.0, "Refrain"), Marker(80.0, "verse 2")]
    found = form.detect(parts, TM, end, marks)
    assert [s.name for s in found] == ["Intro", "Verse 1", "Chorus", "Verse 2"]
    assert found[-1].end_beat == end


def test_section_words_are_recognised():
    assert form.label_for("Pre-Chorus") == ("Pre-Chorus", "")
    assert form.label_for("VERSE 3") == ("Verse", "3")
    assert form.label_for("Coda") == ("Outro", "")
    assert form.label_for("Mary did you know") == ("", "")


def test_import_names_the_sections(tmp_path):
    import mido

    from tests.test_clip_edit import make

    parts, end = _song()
    mid = mido.MidiFile(ticks_per_beat=480)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mid.tracks.append(meta)
    for ch, part in enumerate(parts):
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name=part.name, time=0)])
        events = []
        for n in part.notes:
            if n.lyric:
                events.append((int(n.start_beat * 480), 0, mido.MetaMessage("lyrics", text=n.lyric)))
            events.append((int(n.start_beat * 480), 1, mido.Message("note_on", note=n.pitch, velocity=90, channel=ch)))
            events.append((int(n.end_beat * 480), -1, mido.Message("note_off", note=n.pitch, velocity=0, channel=ch)))
        now = 0
        for t, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
            msg.time = t - now
            now = t
            tr.append(msg)
        mid.tracks.append(tr)
    path = tmp_path / "song.mid"
    mid.save(str(path))
    studio = make(tmp_path)
    studio.project.sections = []
    studio.import_midi(path)
    names = [s.name for s in studio.project.ordered_sections()]
    assert "Chorus 1" in names and "Bridge" in names and names[0] == "Intro"


def test_detect_sections_is_one_undo_step(tmp_path):
    from tests.test_clip_edit import make

    studio = make(tmp_path)
    before = [s.name for s in studio.project.ordered_sections()]
    found = studio.detect_sections()
    assert found
    assert studio.session.undo()
    assert [s.name for s in studio.project.ordered_sections()] == before


def test_the_sheet_converter_keeps_printed_marks():
    music21 = pytest.importorskip("music21")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ai.core import omr

    from music21 import bar, expressions, note, stream

    part = stream.Part()
    for i in range(8):
        m = stream.Measure(number=i + 1)
        if i == 0:
            m.insert(0, expressions.RehearsalMark("A"))
            m.insert(0, expressions.TextExpression("Verse 1"))
        if i == 4:
            m.insert(0, expressions.TextExpression("Chorus"))
            m.insert(0, expressions.TextExpression("cresc."))         # not a section word
        m.append(note.Note("C4", quarterLength=4))
        if i == 3:
            m.rightBarline = bar.Barline("double")
        part.append(m)
    score = stream.Score([part])
    marks = omr.section_marks(score)
    texts = [t for _o, t in marks]
    assert "Verse 1" in texts and "Chorus" in texts and "A" in texts and "cresc." not in texts
    assert any(t == "|" for t in texts)
    chorus = next(o for o, t in marks if t == "Chorus")
    assert chorus == pytest.approx(16.0)
