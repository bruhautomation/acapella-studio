"""Synthetic MIDI files used by the tests."""
from __future__ import annotations

from pathlib import Path

import mido

TPB = 480

# A short SATB progression: (soprano, alto, tenor, bass) per beat.
CHORDS = [
    (72, 67, 64, 48),   # C
    (74, 69, 65, 53),   # F/A -> moving
    (76, 72, 67, 55),   # G
    (72, 67, 64, 48),   # C
    (77, 72, 69, 53),   # F
    (76, 71, 67, 55),   # G
    (76, 72, 67, 60),   # C/E
    (72, 67, 64, 48),   # C
]


def _meta_track(name: str, bpm: float = 96.0, markers: list[tuple[int, str]] | None = None):
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    track.append(mido.MetaMessage("key_signature", key="C", time=0))
    tick = 0
    for beat, text in markers or []:
        at = beat * TPB
        track.append(mido.MetaMessage("marker", text=text, time=at - tick))
        tick = at
    return track


def satb_multitrack(path: Path, markers: bool = True) -> Path:
    """One track per voice -- the common Finale/MuseScore export."""
    mid = mido.MidiFile(ticks_per_beat=TPB)
    mid.tracks.append(
        _meta_track(
            "Conductor",
            markers=[(0, "Verse"), (4, "Chorus")] if markers else None,
        )
    )
    for voice, name in enumerate(["Soprano", "Alto", "Tenor", "Bass"]):
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=name, time=0))
        for i, chord in enumerate(CHORDS):
            pitch = chord[voice]
            track.append(mido.Message("note_on", note=pitch, velocity=90, time=0, channel=voice))
            track.append(
                mido.Message("note_off", note=pitch, velocity=0, time=TPB, channel=voice)
            )
        mid.tracks.append(track)
    mid.save(str(path))
    return path


def satb_single_track(path: Path) -> Path:
    """All four voices stacked in one track -- needs voice separation."""
    mid = mido.MidiFile(ticks_per_beat=TPB)
    mid.tracks.append(_meta_track("Conductor"))
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Choir", time=0))
    for chord in CHORDS:
        for pitch in chord:
            track.append(mido.Message("note_on", note=pitch, velocity=90, time=0))
        for i, pitch in enumerate(chord):
            track.append(
                mido.Message("note_off", note=pitch, velocity=0, time=TPB if i == 0 else 0)
            )
    mid.tracks.append(track)
    mid.save(str(path))
    return path
