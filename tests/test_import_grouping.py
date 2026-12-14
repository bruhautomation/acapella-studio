"""The import screen's tracks: one singer each, pieces of one voice kept together (acapella.midi.grouping).

A score can reach the import with one voice in pieces -- an Alto split into "upper" and "lower" for a few
divisi bars, "Alto 1" and "Alto 2" taking turns -- or with a staff of chords. We sing, so each track must be
one note at a time, but a voice that divides for a bar is still one singer: it must not become three
tracks. These cover the proposal, merge and split, and the screen itself (merge two rows, import one track).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mido
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.midi import grouping  # noqa: E402
from acapella.midi.importer import load_midi  # noqa: E402
from acapella.midi.parts import build_parts  # noqa: E402

TPB = 480


def write(tmp_path, name, tracks):
    """tracks: [(track name, [(start_beat, length_beats, pitch), ...])]"""
    mid = mido.MidiFile(ticks_per_beat=TPB)
    for track_name, notes in tracks:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=track_name, time=0))
        events = []
        for start, length, pitch in notes:
            events.append((round(start * TPB), "note_on", pitch))
            events.append((round((start + length) * TPB), "note_off", pitch))
        events.sort(key=lambda e: (e[0], e[1] == "note_on"))
        clock = 0
        for tick, kind, pitch in events:
            tr.append(mido.Message(kind, note=pitch, velocity=90 if kind == "note_on" else 0, time=tick - clock))
            clock = tick
        mid.tracks.append(tr)
    path = tmp_path / f"{name}.mid"
    mid.save(str(path))
    return path


def line(start, pitches, length=1.0):
    return [(start + i * length, length, p) for i, p in enumerate(pitches)]


def taking_turns(tmp_path):
    """Alto (upper) sings bars 1-4, Alto (lower) bars 5-8 -- never together; plus a Soprano and a Bass."""
    return write(tmp_path, "turns", [
        ("Soprano", line(0, [72, 74, 76, 77] * 8)),
        ("Alto (upper)", line(0, [65, 67, 69, 67] * 4)),
        ("Alto (lower)", line(16, [64, 65, 67, 65] * 4)),
        ("Bass", line(0, [48, 50, 52, 53] * 8)),
    ])


def short_divisi(tmp_path):
    """One alto line of 32 notes; for two beats it divides (a second alto note under the first)."""
    return write(tmp_path, "divisi", [
        ("Alto 1", line(0, [65, 67, 69, 67] * 8)),
        ("Alto 2", [(8.0, 1.0, 60), (9.0, 1.0, 62)]),
    ])


def two_real_voices(tmp_path):
    """Soprano 1 and Soprano 2 sing together all the way: two singers."""
    return write(tmp_path, "ss", [
        ("Soprano 1", line(0, [72, 74, 76, 77] * 4)),
        ("Soprano 2", line(0, [67, 69, 72, 72] * 4)),
    ])


# ------------------------------------------------------------------------------------------ the proposal
def test_pieces_of_one_voice_that_take_turns_are_one_track(tmp_path):
    imported = load_midi(taking_turns(tmp_path))
    rows = grouping.propose(imported)
    assert [r.name for r in rows] == ["Soprano", "Alto", "Bass"]
    alto = grouping.plan_notes(imported, rows[1])
    assert len(alto.notes) == 32 and alto.one_line and alto.dropped == 0
    parts = build_parts(imported, rows)
    assert [(p.name, len(p.notes)) for p in parts] == [("Soprano", 32), ("Alto", 32), ("Bass", 32)]


def test_a_short_divisi_stays_in_its_track_and_says_so(tmp_path):
    imported = load_midi(short_divisi(tmp_path))
    rows = grouping.propose(imported)
    assert len(rows) == 1 and rows[0].name == "Alto"
    pn = grouping.plan_notes(imported, rows[0])
    assert pn.places == [8.0, 9.0] and pn.dropped == 2
    assert [n.pitch for n in pn.notes[8:10]] == [65, 67]     # the line's notes, not the divisi below
    assert "2 place(s)" in rows[0].note and "bar 3" in rows[0].note
    # what is imported is one note at a time
    notes = build_parts(imported, rows)[0].notes
    assert all(a.end_beat <= b.start_beat + 1e-9 for a, b in zip(notes, notes[1:]))


def test_two_voices_singing_together_stay_two_tracks(tmp_path):
    imported = load_midi(two_real_voices(tmp_path))
    assert [r.name for r in grouping.propose(imported)] == ["Soprano 1", "Soprano 2"]


def test_family_names():
    assert grouping.family_name("Alto (lower)") == "Alto"
    assert grouping.family_name("Alto 2") == "Alto"
    assert grouping.family_name("Bass II") == "Bass"
    assert grouping.family_name("Tenor") == "Tenor"


def test_a_two_voice_staff_with_long_tails_is_two_tracks_not_four(tmp_path):
    """Older reader output: a staff of two-note chords whose notes are held into the next ones. Overlapping
    tails made it look four voices deep, so it split into S/A/T/B with a one-note "Bass"."""
    notes = []
    for i, (top, low) in enumerate([(72, 65), (74, 67), (76, 69), (77, 69)] * 6):
        notes += [(i * 1.0, 2.6, top), (i * 1.0, 2.6, low)]     # each held well into the next two beats
    notes.append((24.0, 1.0, 72))
    imported = load_midi(write(tmp_path, "tails", [("Part 1 (upper)", notes)]))
    assert imported.musical_tracks()[0].polyphony >= 4
    rows = grouping.propose(imported)
    assert [r.name for r in rows] == ["Part 1 (upper) - Soprano", "Part 1 (upper) - Alto"]
    assert sorted(len(grouping.plan_notes(imported, r).notes) for r in rows) == [24, 25]   # every note sung
    assert all(grouping.plan_notes(imported, r).one_line for r in rows)     # a held tail is only cut short


def test_a_near_empty_piece_joins_its_staff_and_its_lost_notes_are_counted(tmp_path):
    """Older reader output: a "(lower)" piece of four notes, doubling the staff's lower voice."""
    chords = [(i * 1.0, 1.0, p) for i, c in enumerate([(72, 65), (74, 67), (76, 69), (77, 69)] * 16) for p in c]
    stray = [(0.0, 1.0, 65), (4.0, 1.0, 65), (8.0, 1.0, 64), (13.0, 1.0, 67)]
    imported = load_midi(write(tmp_path, "stray", [("Part 1 (upper)", chords), ("Part 1 (lower)", stray),
                                                     ("Part 2", line(0, [48, 50, 52, 53] * 16))]))
    rows = grouping.propose(imported)
    assert [r.name for r in rows] == ["Part 1 (upper) - Soprano", "Part 1 (upper) - Alto", "Part 2"]
    alto = grouping.plan_notes(imported, rows[1])
    assert len(alto.notes) == 64 and alto.dropped == 4 and "4 note(s) left out" in rows[1].note


def test_a_line_with_the_odd_chord_says_how_many_notes_it_leaves_out(tmp_path):
    notes = line(0, [65, 67, 69, 67] * 8) + [(5.0, 1.0, 60)]
    imported = load_midi(write(tmp_path, "odd", [("Bass Ii", notes)]))
    rows = grouping.propose(imported)
    pn = grouping.plan_notes(imported, rows[0])
    assert len(rows) == 1 and pn.dropped == 1 and len(pn.notes) == 32
    assert "1 note(s) left out" in rows[0].note and "bar 2" in rows[0].note


def test_family_keeps_a_generic_staff_number():
    assert grouping.family_name("Part 1 (lower)") == "Part 1"
    assert grouping.family_name("Part 1 (upper) - Alto") == "Part 1"
    assert grouping.family_name("Part 2") == "Part 2"


# ------------------------------------------------------------------------------------------ merge / split
def test_merge_keeping_the_top_note_and_split_back(tmp_path):
    imported = load_midi(two_real_voices(tmp_path))
    rows = grouping.propose(imported)
    ok, places = grouping.can_merge(imported, rows)
    assert not ok and len(places) == 16
    merged = grouping.merge(imported, rows, keep="top")
    pn = grouping.plan_notes(imported, merged)
    assert [n.pitch for n in pn.notes[:4]] == [72, 74, 76, 77] and pn.dropped == 16
    assert merged.name == "Soprano"
    back = grouping.split(imported, merged)
    assert [r.name for r in back] == ["Soprano 1", "Soprano 2"]


def test_split_a_track_of_chords_into_its_voices(tmp_path):
    chords = [(i * 1.0, 1.0, p) for i, c in enumerate([(72, 64), (74, 65), (76, 67)]) for p in c]
    imported = load_midi(write(tmp_path, "chords", [("Treble", chords)]))
    rows = grouping.propose(imported)              # a chord track is already split
    assert [r.name for r in rows] == ["Treble - Soprano", "Treble - Alto"]
    merged = grouping.merge(imported, rows, keep="top")
    assert [r.name for r in grouping.split(imported, merged)] == ["Treble - Soprano", "Treble - Alto"]


# ------------------------------------------------------------------------------------------ the screen
@pytest.fixture()
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_the_screen_merges_two_rows_and_imports_one_monophonic_track(tmp_path, qt_app):
    from acapella.core.session import Session
    from acapella.midi.build import apply_import
    from acapella.ui.import_tracks import MidiImportDialog

    path = two_real_voices(tmp_path)
    dialog = MidiImportDialog(path)
    assert dialog.table.rowCount() == 2
    assert [dialog.table.item(r, 5).text() for r in range(2)] == ["✓ one line"] * 2

    asked = []
    dialog.ask_overlap = lambda bars: (asked.append(bars), "separate")[1]
    assert dialog.merge_rows([0, 1]) is False                # "keep both as separate tracks"
    assert asked == [[1, 2, 3, 4]] and dialog.table.rowCount() == 2

    dialog.ask_overlap = lambda bars: "top"
    assert dialog.merge_rows([0, 1]) is True
    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 5).text() == "✗ overlaps (16 places, 16 left out)"   # shown, resolved on import
    assert dialog.table.cellWidget(0, 1).text() == "Soprano"
    dialog.table.cellWidget(0, 1).setText("Sopranos")

    session = Session.new()
    apply_import(session, load_midi(path), dialog.selected_plans())
    parts = session.project.score.parts
    assert [p.name for p in parts] == ["Sopranos"]
    notes = parts[0].notes
    assert len(notes) == 16 and [n.pitch for n in notes[:4]] == [72, 74, 76, 77]
    assert all(a.end_beat <= b.start_beat + 1e-9 for a, b in zip(notes, notes[1:]))

    assert dialog.split_row(0) is True and dialog.table.rowCount() == 2
    dialog.close()
