"""Splitting an imported MIDI file into parts a person could actually sing.

A part is one singer. The bug these cover: notes exported with overlapping
tails (ordinary legato) were counted as harmony, so a single melody was torn
into two "voices" and the tune jumped between parts half way through.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mido
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.midi.importer import load_midi  # noqa: E402
from acapella.midi.parts import (  # noqa: E402
    build_parts,
    collapse_to_line,
    plan_for,
    split_preview,
)

MELODY = [60, 62, 64, 65, 67, 65, 64, 62, 60, 72, 71, 69]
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
            tr.append(mido.Message(
                kind, note=pitch, velocity=90 if kind == "note_on" else 0,
                time=tick - clock,
            ))
            clock = tick
        mid.tracks.append(tr)
    path = tmp_path / f"{name}.mid"
    mid.save(str(path))
    return path


def parts_of(path):
    imported = load_midi(path)
    plans = plan_for(imported)
    return imported, plans, build_parts(imported, plans)


def legato(tmp_path, overlap=1.0 / 16.0):
    notes = [(i * 1.0, 1.0 + overlap, p) for i, p in enumerate(MELODY)]
    return write(tmp_path, "legato", [("Lead Vox", notes)])


def satb(tmp_path, chords=((72, 67, 64, 48), (74, 69, 65, 50), (76, 71, 67, 52))):
    notes = [(i * 2.0, 1.9, p) for i, chord in enumerate(chords) for p in chord]
    return write(tmp_path, "satb", [("Choir", notes)])


# --------------------------------------------------------------------------
# Counting voices
# --------------------------------------------------------------------------
def test_a_legato_melody_is_one_voice_not_two(tmp_path):
    imported = load_midi(legato(tmp_path))
    raw = imported.musical_tracks()[0]
    assert raw.polyphony == 1
    assert raw.chord_fraction() == 0.0


def test_real_chords_are_counted_as_voices(tmp_path):
    raw = load_midi(satb(tmp_path)).musical_tracks()[0]
    assert raw.polyphony == 4
    assert raw.chord_fraction() == pytest.approx(1.0)


def test_a_legato_melody_stays_one_part_with_every_note(tmp_path):
    """The regression: the last three notes used to jump to a second part."""
    _imported, plans, parts = parts_of(legato(tmp_path))
    assert plans[0].voice_count == 1
    assert len(parts) == 1
    assert [n.pitch for n in parts[0].notes] == MELODY


def test_a_long_overlap_really_is_harmony(tmp_path):
    """Held notes that overlap for most of their length are two voices."""
    notes = [(i * 1.0, 2.0, p) for i, p in enumerate([60, 64, 67, 72])]
    raw = load_midi(write(tmp_path, "sustained", [("Pad", notes)])).musical_tracks()[0]
    assert raw.polyphony >= 2


def test_four_part_chords_split_into_four_singers(tmp_path):
    _imported, plans, parts = parts_of(satb(tmp_path))
    assert plans[0].voice_count == 4
    assert [p.name for p in parts] == [
        "Choir - Soprano", "Choir - Alto", "Choir - Tenor", "Choir - Bass",
    ]
    assert [n.pitch for n in parts[0].notes] == [72, 74, 76]
    assert [n.pitch for n in parts[3].notes] == [48, 50, 52]


def test_each_split_voice_is_strictly_one_note_at_a_time(tmp_path):
    _imported, _plans, parts = parts_of(satb(tmp_path))
    for part in parts:
        for a, b in zip(part.notes, part.notes[1:]):
            assert a.end_beat <= b.start_beat + 1e-6


# --------------------------------------------------------------------------
# A melody with the odd harmony note
# --------------------------------------------------------------------------
def occasional(tmp_path):
    notes = [(i * 1.0, 0.9, p) for i, p in enumerate(MELODY)]
    notes.append((4.0, 0.9, 79))            # one harmony note, well above
    return write(tmp_path, "occasional", [("Lead Vox", notes)])


def test_one_harmony_note_does_not_split_the_melody(tmp_path):
    _imported, plans, parts = parts_of(occasional(tmp_path))
    assert plans[0].voice_count == 1
    assert "one line" in plans[0].note
    assert len(parts) == 1


def test_the_melody_note_survives_at_full_length(tmp_path):
    """Trimming the overlap instead would leave it a millisecond long."""
    _imported, _plans, parts = parts_of(occasional(tmp_path))
    at_four = [n for n in parts[0].notes if abs(n.start_beat - 4.0) < 1e-6]
    assert len(at_four) == 1
    assert at_four[0].pitch == 67, "the melody note, not the harmony note"
    assert at_four[0].duration == pytest.approx(0.9)


def test_collapsing_keeps_the_line_not_the_top_note(tmp_path):
    from acapella.core.model import Note

    notes = [
        Note(0.0, 0.9, 60), Note(1.0, 1.9, 62),
        Note(2.0, 2.9, 64), Note(2.0, 2.9, 79),     # harmony above the line
    ]
    kept = collapse_to_line(notes)
    assert [n.pitch for n in kept] == [60, 62, 64]


def test_asking_for_two_voices_keeps_the_harmony_note(tmp_path):
    imported = load_midi(occasional(tmp_path))
    plans = plan_for(imported)
    plans[0].voice_count = 2
    parts = build_parts(imported, plans)
    assert len(parts) == 2
    assert sum(len(p.notes) for p in parts) == 13


# --------------------------------------------------------------------------
# The preview the import dialog shows
# --------------------------------------------------------------------------
def test_the_preview_says_what_you_will_get(tmp_path):
    imported = load_midi(satb(tmp_path))
    raw = imported.musical_tracks()[0]
    preview = split_preview(raw, 4)
    assert [name for name, _c, _lo, _hi in preview] == [
        "Soprano", "Alto", "Tenor", "Bass",
    ]
    assert [count for _n, count, _lo, _hi in preview] == [3, 3, 3, 3]
    assert preview[3][2] == 48 and preview[3][3] == 52


def test_the_preview_never_alters_the_imported_score(tmp_path):
    imported = load_midi(occasional(tmp_path))
    raw = imported.musical_tracks()[0]
    before = [(n.start_beat, n.end_beat, n.pitch) for n in raw.notes]
    for voices in (1, 2, 3, 4):
        split_preview(raw, voices)
    assert [(n.start_beat, n.end_beat, n.pitch) for n in raw.notes] == before


def test_the_import_dialog_shows_the_preview_column(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.ui.dialogs import MidiImportDialog

    QApplication.instance() or QApplication([])
    dialog = MidiImportDialog(satb(tmp_path))
    # One chord track becomes one row per voice, each shown as what it will import as.
    assert [p.name for p in dialog.plans] == ["Choir - Soprano", "Choir - Alto", "Choir - Tenor", "Choir - Bass"]
    assert [dialog.table.item(r, 4).text() for r in range(4)] == ["3"] * 4
    assert all(dialog.table.item(r, 5).text() == "✓ one line" for r in range(4))
    dialog.close()
