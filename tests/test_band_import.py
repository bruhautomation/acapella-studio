"""Band arrangements (drums, bass, chords, a tune on an instrument) imported as singers and Beat Box patterns,
and a folder of MIDI files listed in the Song library."""
from __future__ import annotations

import sys
from pathlib import Path

import mido
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import midi_collection  # noqa: E402
from acapella.core.model import PartRole  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.midi import band, grouping  # noqa: E402
from acapella.midi.build import DRUM_TRACK, apply_import  # noqa: E402
from acapella.midi.drum_patterns import drum_blocks, summary  # noqa: E402
from acapella.midi.importer import load_midi  # noqa: E402

TPB = 480
BARS = 8
#: A tune in C, one note a beat, too high for a lead by an octave (C6 and up).
TUNE = [84, 86, 88, 89, 91, 89, 88, 86]
#: I - IV - V - I chords, one per bar, held all bar (C4 - G4 region).
CHORDS = [(60, 64, 67), (60, 65, 69), (59, 62, 67), (60, 64, 67)]


def _track(name: str, channel: int, program: int | None, notes: list[tuple[float, float, int]]) -> mido.MidiTrack:
    """notes: (start beat, length beats, pitch)."""
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name=name, time=0))
    if program is not None:
        tr.append(mido.Message("program_change", channel=channel, program=program, time=0))
    events = []
    for start, length, pitch in notes:
        events.append((int(start * TPB), 1, pitch))
        events.append((int((start + length) * TPB), 0, pitch))
    events.sort(key=lambda e: (e[0], e[1]))
    now = 0
    for tick, on, pitch in events:
        tr.append(mido.Message("note_on" if on else "note_off", channel=channel, note=pitch,
                               velocity=90 if on else 0, time=tick - now))
        now = tick
    return tr


def band_song(path: Path, *, fill_bar: int = 7, tune_name: str = "Flute") -> Path:
    mid = mido.MidiFile(ticks_per_beat=TPB)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(100), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(meta)
    tune = [(bar * 4 + i % 4, 0.9, TUNE[(bar * 4 + i) % len(TUNE)]) for bar in range(BARS) for i in range(4)]
    mid.tracks.append(_track(tune_name, 0, 73, tune))
    chords = [(bar * 4, 4, p) for bar in range(BARS) for p in CHORDS[bar % 4]]
    mid.tracks.append(_track("Piano", 1, 0, chords))
    bass = [(bar * 4 + b, 1, CHORDS[bar % 4][0] - 36) for bar in range(BARS) for b in (0, 2)]
    mid.tracks.append(_track("Bass", 2, 33, bass))
    drums = []
    for bar in range(BARS):
        if bar == fill_bar:                       # a fill: snare sixteenths on beats 3 and 4
            drums += [(bar * 4, 0.1, 36)] + [(bar * 4 + 2 + s / 4, 0.1, 38) for s in range(8)]
            continue
        drums += [(bar * 4, 0.1, 36), (bar * 4 + 2, 0.1, 36), (bar * 4 + 1, 0.1, 38), (bar * 4 + 3, 0.1, 38)]
        drums += [(bar * 4 + e / 2, 0.1, 42) for e in range(8)]
    mid.tracks.append(_track("Drums", 9, None, drums))
    mid.save(str(path))
    return path


def test_the_importer_reads_each_tracks_instrument(tmp_path):
    imported = load_midi(band_song(tmp_path / "song.mid"))
    by_name = {t.name: t for t in imported.musical_tracks()}
    assert by_name["Flute"].program == 73
    assert by_name["Bass"].program == 33
    assert by_name["Drums"].program == -1


def test_a_band_song_is_read_by_job(tmp_path):
    imported = load_midi(band_song(tmp_path / "song.mid"))
    assert band.is_band(imported)
    jobs = {p.raw.name: p.job for p in band.analyse(imported)}
    assert jobs == {"Flute": "melody", "Piano": "harmony", "Bass": "bass", "Drums": "drums"}


def test_a_band_song_imports_as_lead_backing_and_bass_in_singable_ranges(tmp_path):
    imported = load_midi(band_song(tmp_path / "song.mid"))
    rows = grouping.propose(imported)
    sung = [r for r in rows if r.include]
    # The chords' bottom voice is the bass line again (the root): left out, not sung twice.
    assert [r.name for r in sung] == ["Lead", "Soprano", "Alto", "Bass"]
    assert not any("Drums" in r.name for r in rows)              # drums are not a singer
    lead = grouping.plan_notes(imported, sung[0]).notes
    assert sung[0].shift < 0 and sung[0].shift % 12 == 0          # down by octaves: the key stays
    assert all(band.LEAD_RANGE[0] <= n.pitch <= band.LEAD_RANGE[1] for n in lead)
    bass = grouping.plan_notes(imported, sung[-1]).notes
    assert min(n.pitch for n in bass) >= band.BASS_RANGE[0] - 1   # a bass guitar's E1 comes up an octave
    assert band.key_shift(rows) == 0


def test_a_tune_that_fits_no_octave_moves_the_song_and_its_key(tmp_path):
    # A tune that a lead could sing (two octaves) but in no octave of its key: A3 - A5 is a few notes over
    # F5 where it is, and a few under F3 an octave down. Moved by semitones it fits.
    pitches = list(range(57, 82))
    transpose, octave = band.fit_lead(pitches)
    assert transpose != 0
    lo, hi = band.LEAD_RANGE
    assert all(lo <= p + transpose + octave <= hi for p in pitches)
    # ... while a tune with a few high notes keeps its key.
    assert band.fit_lead(list(range(60, 79)))[0] == 0


def test_a_choir_score_is_not_a_band(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=TPB)
    for i, (name, low) in enumerate((("Soprano", 72), ("Alto", 65), ("Tenor", 57), ("Bass", 48))):
        mid.tracks.append(_track(name, i, 0 if i < 3 else 52, [(b, 1, low + b % 3) for b in range(16)]))
    path = tmp_path / "choir.mid"
    mid.save(str(path))
    imported = load_midi(path)
    assert not band.is_band(imported)
    assert [r.name for r in grouping.propose(imported)] == ["Soprano", "Alto", "Tenor", "Bass"]


def test_drums_become_a_groove_and_a_fill(tmp_path):
    imported = load_midi(band_song(tmp_path / "song.mid"))
    drums = [t for t in imported.tracks if t.is_drums]
    blocks = drum_blocks(drums, imported.tempo_map)
    patterns = list({id(b.pattern): b.pattern for b in blocks}.values())
    assert [p.name for p in patterns] == ["Groove 1", "Fill 1"]
    assert blocks[0].start == 0 and blocks[0].length == pytest.approx(28.0)      # seven bars, repeating
    groove = patterns[0]
    assert [lane.id for lane in groove.lanes] == ["kick", "snare", "hat"]
    assert len(groove.hits) == 12 and len([h for h in groove.hits if h.lane == "hat"]) == 8
    assert all(0 < h.velocity <= 1 for h in groove.hits)
    assert summary(blocks) == "2 patterns (1 groove, 1 fill) over 8 bars"


def test_drum_triplets_get_their_own_grid(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=TPB)
    mid.tracks.append(_track("Drums", 9, None, [(b + t / 3, 0.1, 42) for b in range(8) for t in range(3)]))
    path = tmp_path / "shuffle.mid"
    mid.save(str(path))
    imported = load_midi(path)
    blocks = drum_blocks([t for t in imported.tracks if t.is_drums], imported.tempo_map)
    assert blocks[0].pattern.beat_grids == {0: 3, 1: 3, 2: 3, 3: 3}


def test_import_puts_the_drums_on_a_beat_track_once(tmp_path):
    path = band_song(tmp_path / "song.mid")
    session = Session.new()
    imported = load_midi(path)
    project = apply_import(session, imported, grouping.propose(imported), drums_to_beatbox=True)
    beat = [t for t in project.tracks if t.kind == "beat"]
    assert [t.name for t in beat] == [DRUM_TRACK]
    assert len(project.patterns) == 2
    assert sum(c.length_beats for c in project.pattern_clips) == pytest.approx(32.0)
    assert [t.name for t in project.tracks if t.kind != "beat"] == ["Lead", "Soprano", "Alto", "Bass"]

    # Importing again replaces the drum patterns rather than stacking a second set.
    imported = load_midi(path)
    project = apply_import(session, imported, grouping.propose(imported), drums_to_beatbox=True)
    assert len([t for t in project.tracks if t.kind == "beat"]) == 1
    assert len(project.patterns) == 2


#: Four voices of a hymn, one chord a bar: soprano, alto, tenor, bass.
HYMN = [(72, 67, 64, 48), (72, 69, 65, 53), (71, 67, 62, 55), (72, 67, 64, 48)]


def choir_song(path: Path, names=("Soprano", "Alto", "Tenor", "Bass"), program: int | None = 52) -> Path:
    """A four-part a cappella file: a track per voice, each one line."""
    mid = mido.MidiFile(ticks_per_beat=TPB)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90), time=0))
    mid.tracks.append(meta)
    for v, name in enumerate(names):
        notes = [(bar * 4 + b, 1.9, HYMN[bar % 4][v] - (b % 4 == 2)) for bar in range(BARS) for b in (0, 2)]
        mid.tracks.append(_track(name, v, program, notes))
    mid.save(str(path))
    return path


def test_a_midi_folder_lists_only_its_a_cappella_songs(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "settings"))
    folder = tmp_path / "Christmas"
    (folder / "Jingle Bells").mkdir(parents=True)
    band_song(folder / "Jingle Bells" / "jingle bells (2).mid", tune_name="Flute")
    choir_song(folder / "Jingle Bells" / "Jingle Bells.mid")
    choir_song(folder / "Jingle Bells" / "jingle bells choir.mid", names=("Track 1", "Track 2", "Track 3", "Track 4"),
               program=None)
    band_song(folder / "Deck the Halls.mid")
    choir_song(folder / "Silent Night.mid", names=("Flute", "Oboe", "Clarinet", "Bassoon"), program=71)
    (folder / "broken.mid").write_bytes(b"not a midi file")

    seen = []
    data = midi_collection.scan(folder, progress=lambda done, total, name: seen.append(name) or True)
    assert len(seen) == 6
    assert any(e.get("error") for e in data["entries"].values())          # indexed, so not read again
    why = {Path(k).name: e.get("not_a_cappella") for k, e in data["entries"].items()}
    assert why["Deck the Halls.mid"] == "has drums"                        # a band arrangement
    assert why["Silent Night.mid"] == "written for instruments, not voices"  # clean lines, but woodwinds
    assert why["jingle bells choir.mid"] == ""                             # four unnamed lines, SATB ranges
    pieces = midi_collection.pieces(midi_collection.load_index())
    assert sorted(p.midi_path.name for p in pieces) == ["Jingle Bells.mid", "jingle bells choir.mid"]
    assert {p.title for p in pieces} == {"Jingle Bells (version 1 of 2)", "Jingle Bells (version 2 of 2)"}
    named = next(p for p in pieces if p.midi_path.name == "Jingle Bells.mid")
    assert named.style == "My MIDI: Christmas" and named.voicing == "SATB"
    assert named.part_names == ["Soprano", "Alto", "Tenor", "Bass"]
    assert midi_collection.is_collection(named)

    # A second scan reads nothing that has not changed.
    seen.clear()
    midi_collection.scan(folder, progress=lambda done, total, name: seen.append(name) or True)
    assert seen == []
