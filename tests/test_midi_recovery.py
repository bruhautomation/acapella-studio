"""Notes that used to go missing on import.

Every case here was found by measuring real files: note-ons in the file against
notes in the finished parts. The worst of them emptied whole tracks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mido
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import Note, PartRole  # noqa: E402
from acapella.core.score_edit import normalise  # noqa: E402
from acapella.midi.importer import load_midi  # noqa: E402
from acapella.midi.parts import (  # noqa: E402
    build_parts,
    collapse_to_line,
    enforce_monophony,
    plan_for,
    split_voices,
)

TPB = 480


def write(path: Path, events, ticks_per_beat: int = TPB, type0: bool = False) -> Path:
    """``events``: [(tick, "on"/"off", pitch, channel)] in one track."""
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat, type=0 if type0 else 1)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Take", time=0))
    clock = 0
    for tick, kind, pitch, channel in sorted(events, key=lambda e: (e[0], e[1] == "on")):
        track.append(mido.Message(
            "note_on" if kind == "on" else "note_off", note=pitch, channel=channel,
            velocity=90 if kind == "on" else 0, time=tick - clock,
        ))
        clock = tick
    mid.tracks.append(track)
    mid.save(str(path))
    return path


def notes_of(path: Path):
    imported = load_midi(path)
    return imported, [n for t in imported.tracks for n in t.notes]


# --------------------------------------------------------------------------
# Pairing note-ons with note-offs
# --------------------------------------------------------------------------
def test_a_pitch_struck_again_on_the_same_tick_keeps_both_notes(tmp_path):
    """This emptied entire tracks: 8 notes in, 0 out."""
    events = []
    for bar in range(4):
        base = bar * 960
        events += [
            (base, "on", 60, 0), (base + 480, "on", 60, 0),
            (base + 480, "off", 60, 0), (base + 960, "off", 60, 0),
        ]
    _imported, notes = notes_of(write(tmp_path / "restrike.mid", events))
    assert len(notes) == 8
    assert all(n.end_beat - n.start_beat == pytest.approx(1.0) for n in notes)


def test_an_overlapping_restrike_keeps_its_length(tmp_path):
    events = [
        (0, "on", 60, 0), (240, "on", 60, 0), (480, "off", 60, 0), (720, "off", 60, 0),
    ]
    _imported, notes = notes_of(write(tmp_path / "overlap.mid", events))
    spans = sorted((round(n.start_beat, 3), round(n.end_beat, 3)) for n in notes)
    assert spans == [(0.0, 1.0), (0.5, 1.5)], "oldest note-on closes first"


def test_a_note_still_held_at_the_end_is_kept(tmp_path):
    _imported, notes = notes_of(write(tmp_path / "hanging.mid", [(0, "on", 67, 0)]))
    assert len(notes) == 1 and notes[0].end_beat > notes[0].start_beat


# --------------------------------------------------------------------------
# Splitting one track into singers
# --------------------------------------------------------------------------
def test_a_voice_that_is_still_singing_does_not_take_the_next_note():
    """An entry under a held note is a second singer, not the same one."""
    notes = [Note(0.0, 8.0, 72), Note(2.0, 8.0, 64)]
    voices = split_voices(notes, 2)
    assert len(voices) == 2
    assert [n.pitch for n in voices[0]] == [72]
    assert [n.pitch for n in voices[1]] == [64]
    for voice in voices:
        assert voice[0].end_beat == pytest.approx(8.0), "neither is cut short"


def test_a_rolled_chord_becomes_one_note_per_voice():
    notes = [
        Note(0.00, 4.0, 72), Note(0.08, 4.0, 67),
        Note(0.16, 4.0, 64), Note(0.24, 4.0, 48),
    ]
    voices = [enforce_monophony(v) for v in split_voices(notes, 4)]
    assert [len(v) for v in voices] == [1, 1, 1, 1]
    assert min(n.end_beat - n.start_beat for v in voices for n in v) > 3.0


def test_asking_for_fewer_voices_keeps_the_outer_ones():
    notes = [Note(0.0, 1.0, p) for p in (72, 67, 64, 48)]
    voices = split_voices(notes, 2)
    kept = sorted(n.pitch for v in voices for n in v)
    assert kept == [48, 72], "the top and the bottom, not the top two"


# --------------------------------------------------------------------------
# Notes crushed to nothing
# --------------------------------------------------------------------------
def test_a_note_trimmed_to_nothing_is_dropped_not_left_as_a_stub():
    """A stub survives the import and is deleted by the first edit."""
    notes = [Note(0.0, 1.0, 60), Note(0.0005, 1.0, 62)]
    kept = enforce_monophony(notes)
    assert len(kept) == 1 and kept[0].pitch == 62


def test_the_note_count_after_import_survives_an_edit(tmp_path):
    from acapella.core.model import ScorePart

    events = []
    for i in range(6):                       # very short, nearly simultaneous
        events += [(i * 20, "on", 60 + i, 0), (i * 20 + 15, "off", 60 + i, 0)]
    imported = load_midi(write(tmp_path / "stubs.mid", events))
    parts = build_parts(imported, plan_for(imported))
    before = sum(len(p.notes) for p in parts)
    for part in parts:
        normalise(part)
    assert sum(len(p.notes) for p in parts) == before
    assert isinstance(parts[0], ScorePart)


# --------------------------------------------------------------------------
# Grace notes and runs
# --------------------------------------------------------------------------
def test_a_grace_note_before_a_chord_is_not_dropped():
    line = [Note(float(i), i + 0.9, 60 + i) for i in range(4)]
    grace = Note(1.98, 2.0, 71)              # just before the note at 2.0
    harmony = [Note(3.0, 3.9, 79)]           # a real chord elsewhere
    kept = collapse_to_line(line + [grace] + harmony)
    assert grace in kept, "close in time, but not sounding with anything"
    assert len([n for n in kept if abs(n.start_beat - 3.0) < 1e-6]) == 1


# --------------------------------------------------------------------------
# Channels and drums
# --------------------------------------------------------------------------
def test_one_track_carrying_several_channels_becomes_several_parts(tmp_path):
    events = []
    for i, (pitch, channel) in enumerate([(72, 0), (60, 1), (48, 2)]):
        for bar in range(2):
            events += [(bar * 960, "on", pitch, channel),
                       (bar * 960 + 480, "off", pitch, channel)]
    imported = load_midi(write(tmp_path / "multi.mid", events, type0=True))
    musical = imported.musical_tracks()
    assert len(musical) == 3
    assert len({t.index for t in musical}) == 3, "each needs its own plan"


def test_drums_are_kept_out_of_the_singing(tmp_path):
    events = []
    for bar in range(2):
        base = bar * 960
        events += [(base, "on", 72, 0), (base + 480, "off", 72, 0)]
        events += [(base, "on", 36, 9), (base + 120, "off", 36, 9)]   # channel 10
    imported = load_midi(write(tmp_path / "drums.mid", events, type0=True))
    drums = [t for t in imported.musical_tracks() if t.is_drums]
    assert len(drums) == 1 and drums[0].notes

    plans = plan_for(imported)
    drum_plan = next(p for p in plans if p.track_index == drums[0].index)
    assert not drum_plan.include
    assert drum_plan.role is PartRole.VOCAL_PERCUSSION

    parts = build_parts(imported, plans)
    assert all(n.pitch == 72 for p in parts for n in p.notes), "no kit in the voices"
